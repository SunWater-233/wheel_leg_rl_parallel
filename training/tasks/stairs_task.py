"""Bidirectional step-down and forward autonomous step-up + safe stall-exit task controller."""

from __future__ import annotations

import torch
from genesis.utils.geom import transform_by_quat
from torch.nn.functional import smooth_l1_loss

from robots.v02.adapter import FRONT_PLATE_PROBES, REAR_PLATE_PROBES
from tasks.terrains.stairs_mixed import STEP_DOWN_SURFACE, STEP_UP_SURFACE, StairsMixedLanes


class StairsTaskManager:
    """Manages per-env state, command scheduling, and dense rewards for vertical step-down and step-up."""

    def __init__(self, env, settings):
        self.env = env
        self.cfg = settings["stairs_task"]
        n = env.num_envs
        dev = env.device

        surfaces = env.lanes.surfaces if isinstance(env.lanes, StairsMixedLanes) else ()
        self.step_down_surface = surfaces.index(STEP_DOWN_SURFACE) if STEP_DOWN_SURFACE in surfaces else -1
        self.step_up_surface = surfaces.index(STEP_UP_SURFACE) if STEP_UP_SURFACE in surfaces else -1
        self.active = self.step_down_surface >= 0 or self.step_up_surface >= 0

        self.step_down_heights = (
            env.commands.new_tensor(env.lanes.step_down_heights)
            if isinstance(env.lanes, StairsMixedLanes) else env.commands.new_zeros(3)
        )
        self.step_up_heights = (
            env.commands.new_tensor(env.lanes.step_up_heights)
            if isinstance(env.lanes, StairsMixedLanes) else env.commands.new_zeros(3)
        )
        self.step_down_speeds = env.commands.new_tensor(self.cfg["step_down_speeds"])
        self.step_up_climb_speeds = env.commands.new_tensor(self.cfg["step_up_climb_speeds"])
        self.step_up_low_speeds = env.commands.new_tensor(self.cfg["step_up_low_speeds"])

        # Step-down per-env state
        self.sd_dir = torch.ones(n, device=dev)
        self.sd_speed = torch.zeros(n, device=dev)
        self.sd_release_mode = torch.zeros(n, dtype=torch.long, device=dev)  # 0=edge, 1=landing, 2=keep
        self.sd_released = torch.zeros(n, dtype=torch.bool, device=dev)
        self.sd_crossed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.sd_landed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.sd_release_x = torch.zeros(n, device=dev)
        self.sd_post_edge_s = torch.zeros(n, device=dev)
        self.sd_height = torch.zeros(n, device=dev)

        # Step-up per-env state
        self.su_speed = torch.zeros(n, device=dev)
        self.su_height = torch.zeros(n, device=dev)
        self.su_approached = torch.zeros(n, dtype=torch.bool, device=dev)
        self.su_ever_upper = torch.zeros(n, dtype=torch.bool, device=dev)
        self.su_cleared = torch.zeros(n, dtype=torch.bool, device=dev)
        self.su_stall_timer = torch.zeros(n, device=dev)
        self.su_stalled = torch.zeros(n, dtype=torch.bool, device=dev)
        self.su_retreat_done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.su_release_x = torch.full((n,), 10.0, device=dev)
        self.su_released = torch.zeros(n, dtype=torch.bool, device=dev)
        self.su_prev_wheel_z = torch.zeros(n, device=dev)
        self.su_prev_x = torch.zeros(n, device=dev)

        self._front_probes = env.commands.new_tensor(FRONT_PLATE_PROBES)
        self._rear_probes = env.commands.new_tensor(REAR_PLATE_PROBES)

    def is_step_down(self, ids=None):
        if self.step_down_surface < 0:
            return torch.zeros(self.env.num_envs if ids is None else ids.numel(), dtype=torch.bool, device=self.env.device)
        surf = self.env.surface if ids is None else self.env.surface[ids]
        return surf == self.step_down_surface

    def is_step_up(self, ids=None):
        if self.step_up_surface < 0:
            return torch.zeros(self.env.num_envs if ids is None else ids.numel(), dtype=torch.bool, device=self.env.device)
        surf = self.env.surface if ids is None else self.env.surface[ids]
        return surf == self.step_up_surface

    def ground_height_overlay(self, points, base_z):
        """Overlay exact vertical box height for step_down and step_up lanes."""
        if not self.active:
            return base_z
        env = self.env
        lanes = env.lanes
        y_ok = (points[..., 1] - env.spawn_y[:, None]).abs() <= lanes.step_down_half_width
        z = base_z
        if self.step_down_surface >= 0:
            sd = (env.surface == self.step_down_surface)[:, None] & y_ok & (points[..., 0].abs() <= lanes.step_down_half_length)
            z = torch.where(sd, self.sd_height[:, None], z)
        if self.step_up_surface >= 0:
            su = (
                (env.surface == self.step_up_surface)[:, None]
                & y_ok
                & (points[..., 0] >= lanes.step_up_x_start)
                & (points[..., 0] <= lanes.step_up_x_end)
            )
            z = torch.where(su, self.su_height[:, None], z)
        return z

    def place_on_reset(self, ids, qpos, variant, height):
        """Customize initial x, yaw skew, z, and leg height for step_down and step_up resets."""
        env = self.env
        if not self.active or not env.auto_commands:
            return height
        dev = env.device
        lanes = env.lanes
        n = ids.numel()
        var_clamped = variant.clamp_max(2)

        sd_mask = self.is_step_down(ids)
        if sd_mask.any():
            sd_ids = ids[sd_mask]
            m = sd_ids.numel()
            rev = torch.rand(m, device=dev) < 0.5
            direction = torch.where(rev, -1.0, 1.0)
            self.sd_dir[sd_ids] = direction
            env.traversal_reverse[sd_ids] = rev
            h_drop = self.step_down_heights[var_clamped[sd_mask]]
            self.sd_height[sd_ids] = h_drop
            # Spawn on deck facing along direction with random distance and yaw skew
            spawn_x = direction * (lanes.step_down_spawn_x + (torch.rand(m, device=dev) - 0.5) * 0.50)
            qpos[sd_mask, env.base_xy[0]] = spawn_x
            env.spawn_x[sd_ids] = spawn_x
            skew = (torch.rand(m, device=dev) * 2.0 - 1.0) * float(self.cfg["step_down_skew_rad"])
            qpos[sd_mask, env.base_quat[0]] = torch.cos(0.5 * skew)
            qpos[sd_mask, env.base_quat[1]] = 0.0
            qpos[sd_mask, env.base_quat[2]] = 0.0
            qpos[sd_mask, env.base_quat[3]] = torch.sin(0.5 * skew)
            # Sample heights focusing on 0.20..0.24 (and up to 0.28)
            h_lo, h_hi = self.cfg["step_down_height_range"]
            sd_rob_h = h_lo + torch.rand(m, device=dev) * (h_hi - h_lo)
            height = torch.where(sd_mask, sd_rob_h.new_zeros(n).scatter(0, sd_mask.nonzero(as_tuple=True)[0], sd_rob_h), height)
            # Sample speed and release mode
            s_idx = torch.randint(self.step_down_speeds.numel(), (m,), device=dev)
            self.sd_speed[sd_ids] = self.step_down_speeds[s_idx]
            u_rel = torch.rand(m, device=dev)
            p_edge = float(self.cfg["step_down_edge_release_prob"])
            p_land = float(self.cfg["step_down_landing_release_prob"])
            rel_mode = torch.where(u_rel < p_edge, 0, torch.where(u_rel < p_edge + p_land, 1, 2))
            self.sd_release_mode[sd_ids] = rel_mode
            self.sd_released[sd_ids] = False
            self.sd_crossed[sd_ids] = False
            self.sd_landed[sd_ids] = False
            self.sd_release_x[sd_ids] = 0.0
            self.sd_post_edge_s[sd_ids] = 0.0

        su_mask = self.is_step_up(ids)
        if su_mask.any():
            su_ids = ids[su_mask]
            m = su_ids.numel()
            env.traversal_reverse[su_ids] = False
            h_step = self.step_up_heights[var_clamped[su_mask]]
            self.su_height[su_ids] = h_step
            # Spawn on lower floor ahead of x=0 vertical step face
            spawn_x = -(0.65 + torch.rand(m, device=dev) * 1.15)
            qpos[su_mask, env.base_xy[0]] = spawn_x
            env.spawn_x[su_ids] = spawn_x
            skew = (torch.rand(m, device=dev) * 2.0 - 1.0) * float(self.cfg["step_up_skew_rad"])
            qpos[su_mask, env.base_quat[0]] = torch.cos(0.5 * skew)
            qpos[su_mask, env.base_quat[1]] = 0.0
            qpos[su_mask, env.base_quat[2]] = 0.0
            qpos[su_mask, env.base_quat[3]] = torch.sin(0.5 * skew)
            h_lo, h_hi = self.cfg["step_up_height_range"]
            su_rob_h = h_lo + torch.rand(m, device=dev) * (h_hi - h_lo)
            height = torch.where(su_mask, su_rob_h.new_zeros(n).scatter(0, su_mask.nonzero(as_tuple=True)[0], su_rob_h), height)
            # Sample climbable vs low/stall-prone speed
            is_low = torch.rand(m, device=dev) < float(self.cfg["step_up_low_speed_prob"])
            c_idx = torch.randint(self.step_up_climb_speeds.numel(), (m,), device=dev)
            l_idx = torch.randint(self.step_up_low_speeds.numel(), (m,), device=dev)
            self.su_speed[su_ids] = torch.where(is_low, self.step_up_low_speeds[l_idx], self.step_up_climb_speeds[c_idx])
            # Optional mid-approach throttle release
            do_rel = torch.rand(m, device=dev) < float(self.cfg["step_up_mid_release_prob"])
            rel_x = -0.45 + torch.rand(m, device=dev) * 0.50
            self.su_release_x[su_ids] = torch.where(do_rel, rel_x, torch.full_like(rel_x, 10.0))
            self.su_released[su_ids] = False
            self.su_approached[su_ids] = False
            self.su_ever_upper[su_ids] = False
            self.su_cleared[su_ids] = False
            self.su_stall_timer[su_ids] = 0.0
            self.su_stalled[su_ids] = False
            self.su_retreat_done[su_ids] = False
            self.su_prev_wheel_z[su_ids] = 0.0
            self.su_prev_x[su_ids] = spawn_x

        return height

    def sample_goals(self, ids):
        """Return (mask_handled, motion[N,2], duration[N]) for step_down & step_up envs."""
        env = self.env
        n = ids.numel()
        handled = torch.zeros(n, dtype=torch.bool, device=env.device)
        motion = env.commands.new_zeros((n, 2))
        duration = env.commands.new_full((n,), env.max_episode_length * env.control_dt)
        if not self.active or n == 0:
            return handled, motion, duration

        sd_mask = self.is_step_down(ids)
        if sd_mask.any():
            sd_ids = ids[sd_mask]
            vx = (self.sd_dir[sd_ids] * self.sd_speed[sd_ids]).masked_fill(self.sd_released[sd_ids], 0.0)
            motion[sd_mask, 0] = vx
            motion[sd_mask, 1] = 0.0
            handled |= sd_mask

        su_mask = self.is_step_up(ids)
        if su_mask.any():
            su_ids = ids[su_mask]
            vx = self.su_speed[su_ids].masked_fill(self.su_released[su_ids], 0.0)
            motion[su_mask, 0] = vx
            motion[su_mask, 1] = 0.0
            handled |= su_mask

        return handled, motion, duration

    def step_triggers(self, done, lin_vel, extras):
        """Update step-down release triggers and step-up climb/stall state machine each control tick."""
        if not self.active or not self.env.auto_commands:
            return
        env = self.env
        dt = env.control_dt
        lanes = env.lanes
        pos = env.robot.get_pos()
        wheels = torch.stack([w.get_anchor_pos() for w in env.wheels], dim=1)
        wheel_bot_z = wheels[..., 2] - env.wheel_radius
        loaded = extras["wheel_contacts"]

        sd = self.is_step_down() & ~done
        if sd.any():
            along_x = pos[:, 0] * self.sd_dir
            wheel_along_edge = wheels[..., 0] * self.sd_dir[:, None] - lanes.step_down_half_length
            on_lower = (wheel_along_edge >= 0.02) & (wheel_bot_z <= 0.025) & loaded
            crossed_now = wheel_along_edge.amax(dim=1) >= 0.05
            self.sd_crossed |= sd & crossed_now
            self.sd_landed |= sd & on_lower.any(dim=1)
            self.sd_post_edge_s = torch.where(sd & self.sd_crossed, self.sd_post_edge_s + dt, 0.0)
            edge_trig = (self.sd_release_mode == 0) & crossed_now
            land_trig = (self.sd_release_mode == 1) & on_lower.any(dim=1)
            new_rel = sd & ~self.sd_released & (edge_trig | land_trig)
            if new_rel.any():
                self.sd_released |= new_rel
                self.sd_release_x = torch.where(new_rel, along_x, self.sd_release_x)
                env.goals[new_rel, 0] = 0.0
                # Mix instant release (matching real 12/6 log) and 4.0 m/s^2 chassis ramp
                instant = torch.rand(new_rel.sum().item(), device=env.device) < 0.5
                rel_ids = new_rel.nonzero(as_tuple=True)[0]
                env.direct_episode[rel_ids] = instant
                env.motion_step[rel_ids, 0] = float(self.cfg["step_down_brake_accel"]) * dt

        su = self.is_step_up() & ~done
        if su.any():
            wheel_x = wheels[..., 0]
            near = wheel_x.amax(dim=1) >= -0.18
            self.su_approached |= su & near
            on_upper = (wheel_x >= -0.02) & (wheel_bot_z >= self.su_height[:, None] - 0.015) & loaded
            on_lower = (wheel_x < -0.04) & (wheel_bot_z <= 0.025) & loaded
            self.su_ever_upper |= su & on_upper.any(dim=1)
            self.su_cleared |= su & on_upper.all(dim=1) & (pos[:, 0] >= 0.30)

            # Mid-approach throttle release trigger
            rel_trig = su & ~self.su_released & (pos[:, 0] >= self.su_release_x)
            if rel_trig.any():
                self.su_released |= rel_trig
                env.goals[rel_trig, 0] = 0.0

            # Stall detection: near step, forward command active, not cleared, no x advance and no wheel lift
            dx_rate = (pos[:, 0] - self.su_prev_x) / dt
            dz_rate = (wheel_bot_z.amax(dim=1) - self.su_prev_wheel_z) / dt
            making_progress = (dx_rate > 0.08) | (dz_rate > 0.04)
            stuck = (
                su & self.su_approached & ~self.su_cleared & ~self.su_released
                & (env.goals[:, 0] > 0.05) & (pos[:, 0] < 0.25) & ~making_progress
            )
            self.su_stall_timer = torch.where(stuck, self.su_stall_timer + dt, 0.0)
            self.su_stalled |= stuck & (self.su_stall_timer >= float(self.cfg["step_up_stall_window_s"]))
            self.su_retreat_done |= (
                su & self.su_stalled & self.su_ever_upper & on_lower.all(dim=1) & (pos[:, 0] <= -0.22)
            )
            self.su_prev_x = torch.where(su, pos[:, 0], self.su_prev_x)
            self.su_prev_wheel_z = torch.where(su, wheel_bot_z.amax(dim=1), self.su_prev_wheel_z)

    def reward_and_overrides(self, lin_vel, ang_vel, gravity, contact, wheels, wheel_vel, actions, fallen):
        """Return (bonus_reward, forward_target_override_mask, forward_target_override_val, relax_height_mask)."""
        env = self.env
        zero = torch.zeros(env.num_envs, device=env.device)
        false_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        if not self.active:
            return zero, false_mask, zero, false_mask

        dt = env.control_dt
        lanes = env.lanes
        pos = env.robot.get_pos()
        quat = env.robot.get_quat().contiguous()
        wheel_bot_z = wheels[..., 2] - env.wheel_radius
        loaded = contact[:, env.wheel_links, 2] > 5.0
        reward = torch.zeros(env.num_envs, device=env.device)
        override_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        override_val = torch.zeros(env.num_envs, device=env.device)
        relax_height = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

        # Plate contact impulse penalty (applies on all surfaces when split base is active)
        plate_w = float(self.cfg["plate_contact_impulse_weight"])
        if plate_w > 0.0 and env.plate_links:
            plate_f = contact[:, env.plate_links].norm(dim=-1).amax(dim=1).nan_to_num(0.0)
            plate_excess = (plate_f - 3.0).clamp_min(0.0)
            reward -= plate_w * (plate_excess / 25.0).clamp_max(4.0)

        # ---- 1. Step-Down Rewards ----
        sd = self.is_step_down() & ~fallen
        if sd.any():
            along_x = pos[:, 0] * self.sd_dir
            wheel_along_edge = wheels[..., 0] * self.sd_dir[:, None] - lanes.step_down_half_length
            in_edge_window = sd & (wheel_along_edge.amax(dim=1) >= -0.30) & (self.sd_post_edge_s <= 1.2)
            # Pitch rate & tilt control during edge crossing / landing
            ep_w = float(self.cfg["step_down_edge_pitch_rate_weight"])
            if ep_w > 0.0:
                ep_term = smooth_l1_loss(ang_vel[:, 1] / 0.5, zero, reduction="none").nan_to_num(0.0)
                reward -= ep_w * torch.where(in_edge_window, ep_term, zero)
            # Trailing plate clearance margin reward near the edge
            clr_w = float(self.cfg["step_down_clearance_weight"])
            if clr_w > 0.0:
                probes = torch.cat((self._front_probes, self._rear_probes), dim=0)
                p_local = probes[None, :, :].expand(env.num_envs, -1, -1).contiguous()
                q_exp = quat[:, None, :].expand(-1, probes.shape[0], -1).contiguous()
                p_world = transform_by_quat(p_local, q_exp) + pos[:, None, :]
                g_z = env.ground_height_at(p_world).nan_to_num(0.0)
                clear = (p_world[..., 2] - g_z).nan_to_num(0.05)
                front_c = clear[:, :len(FRONT_PLATE_PROBES)].amin(dim=1)
                rear_c = clear[:, len(FRONT_PLATE_PROBES):].amin(dim=1)
                trail_c = torch.where(self.sd_dir > 0, rear_c, front_c)
                low_clear = (0.025 - trail_c).clamp(0.0, 0.15) / 0.025
                reward -= clr_w * torch.where(in_edge_window, low_clear.square(), zero)
            # Post-release braking: penalize EXCESS same-direction coasting above slewed command + reward clean settle!
            braking_sd = sd & self.sd_released & (self.sd_landed | loaded.any(dim=1))
            sb_w = float(self.cfg["step_down_brake_slip_weight"])
            if sb_w > 0.0:
                cmd_same_dir = (env.commands[:, 0] * self.sd_dir).clamp_min(0.0)
                same_dir_v = (lin_vel[:, 0] * self.sd_dir).clamp_min(0.0)
                excess_v = (same_dir_v - cmd_same_dir).clamp_min(0.0)
                wheel_cmd_v = (actions[:, 4:].mean(dim=1) * 10.0 * env.wheel_radius * self.sd_dir).clamp_min(0.0)
                excess_wheel_v = (wheel_cmd_v - cmd_same_dir - 0.15).clamp_min(0.0)
                coast_dist = (along_x - self.sd_release_x - 0.35).clamp_min(0.0)
                per_wheel_load = loaded.float().mean(dim=1)
                brake_term = per_wheel_load * (
                    smooth_l1_loss(excess_v / 0.15, zero, reduction="none")
                    + 0.7 * smooth_l1_loss(excess_wheel_v / 0.20, zero, reduction="none")
                    + 0.8 * smooth_l1_loss(coast_dist / 0.25, zero, reduction="none")
                )
                reward -= sb_w * torch.where(braking_sd, brake_term.nan_to_num(0.0), zero)
                # Positive upright landing & rapid settling bonus on lower level
                upright = torch.exp(-(gravity[:, 0] / 0.20).square()) * torch.exp(-(gravity[:, 1] / 0.18).square())
                calm_stop = torch.exp(-(lin_vel[:, :2].norm(dim=1) / 0.15).square())
                landed_both = sd & self.sd_landed & loaded.all(dim=1)
                settle_bonus = upright * (1.2 + 2.0 * (self.sd_released & (cmd_same_dir <= 0.05)).float() * calm_stop)
                reward += torch.where(landed_both, settle_bonus.nan_to_num(0.0), zero)
            # Relax height tracking slightly while airborne/crossing edge on big drops
            relax_height |= sd & (wheel_along_edge.amax(dim=1) >= -0.15) & (self.sd_post_edge_s <= 0.65)

        # ---- 2. Step-Up & Low-Speed Stall/Retreat Rewards ----
        su = self.is_step_up() & ~fallen
        if su.any():
            wheel_x = wheels[..., 0]
            on_upper = (wheel_x >= -0.02) & (wheel_bot_z >= self.su_height[:, None] - 0.015) & loaded
            on_lower = (wheel_x < -0.04) & (wheel_bot_z <= 0.025) & loaded
            wheel_lin_v = wheel_vel * env.wheel_direction * env.wheel_radius

            climbing = su & ~self.su_stalled & ~self.su_released & (env.goals[:, 0] > 0.05)
            near_climb = climbing & (wheel_x.amax(dim=1) >= -0.35) & ~self.su_cleared
            relax_height |= near_climb

            # Dense wheel lift + body lift + forward progress + upper-deck support + edge clearance
            h_norm = self.su_height.clamp_min(0.02)
            lift_frac = (wheel_bot_z.clamp_min(0.0) / h_norm[:, None]).clamp(0.0, 1.0).mean(dim=1)
            body_lift = ((pos[:, 2] - 0.13) / h_norm).clamp(0.0, 1.2)
            prog_w = float(self.cfg["step_up_progress_weight"])
            if prog_w > 0.0:
                fwd_prog = lin_vel[:, 0].clamp(0.0, 1.0)
                climb_term = 1.4 * lift_frac + 0.5 * body_lift + 0.8 * fwd_prog
                reward += prog_w * torch.where(near_climb, climb_term.nan_to_num(0.0), zero)
                # Reward upper deck wheel support and full body clearance
                upper_count = on_upper.float().sum(dim=1)
                upright = torch.exp(-(gravity[:, 0] / 0.25).square()) * torch.exp(-(gravity[:, 1] / 0.20).square())
                support_term = upright * (1.0 * upper_count + 2.2 * self.su_cleared.float())
                reward += prog_w * torch.where(climbing, support_term.nan_to_num(0.0), zero)

            # Stall Case A: stuck at lower level -> stop pushing forward, hold calm upright balance
            lower_stall = su & self.su_stalled & ~self.su_ever_upper & ~self.su_released
            # Stall Case B: partially climbed & stuck -> controlled retreat to lower floor, then stop
            partial_retreat = su & self.su_stalled & self.su_ever_upper & ~self.su_retreat_done
            partial_settled = su & self.su_stalled & self.su_ever_upper & self.su_retreat_done

            hold_still = lower_stall | partial_settled | (su & self.su_released)
            override_mask |= hold_still | partial_retreat
            override_val = torch.where(partial_retreat, torch.full_like(override_val, -0.25), override_val)
            override_val = torch.where(hold_still, torch.zeros_like(override_val), override_val)

            exit_w = float(self.cfg["step_up_safe_exit_weight"])
            if exit_w > 0.0:
                upright = torch.exp(-(gravity[:, 0] / 0.18).square()) * torch.exp(-(gravity[:, 1] / 0.15).square())
                calm_v = torch.exp(-(lin_vel[:, :2].norm(dim=1) / 0.10).square())
                calm_w = torch.exp(-(wheel_lin_v.abs().mean(dim=1) / 0.15).square())
                push_pen = (wheel_lin_v.mean(dim=1) - 0.10).clamp_min(0.0).square()
                hold_term = upright * (0.6 * calm_v + 0.6 * calm_w + 0.4 * on_lower.all(dim=1).float()) - 1.5 * push_pen
                reward += exit_w * torch.where(hold_still, hold_term.nan_to_num(0.0), zero)
                retreat_prog = (-lin_vel[:, 0]).clamp(0.0, 0.40) / 0.25
                retreat_term = upright * (0.8 * retreat_prog + 0.6 * on_lower.float().mean(dim=1))
                reward += exit_w * torch.where(partial_retreat, retreat_term.nan_to_num(0.0), zero)

        reward = torch.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0)
        return reward, override_mask, override_val, relax_height
