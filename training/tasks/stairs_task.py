"""Bidirectional step-down and forward autonomous step-up + safe stall-exit task controller."""

from __future__ import annotations

from math import tau

import torch
from genesis.utils.geom import inv_transform_by_quat, transform_by_quat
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
        self.su_max_x = torch.zeros(n, device=dev)
        self.su_max_wheel_z = torch.zeros(n, device=dev)
        self.allow_body_slide = bool(self.cfg.get("step_up_allow_body_slide", False))
        self.standup_spawn_prob = float(self.cfg.get("step_up_standup_spawn_prob", 0.0))
        self.su_standup_spawn = torch.zeros(n, dtype=torch.bool, device=dev)
        self.su_belly_timer = torch.zeros(n, device=dev)
        self.su_upright_clear_s = torch.zeros(n, device=dev)
        self.su_slide_timer = torch.zeros(n, device=dev)
        self.su_max_wrap_rad = torch.zeros(n, device=dev)
        self.su_rescue_active = torch.zeros(n, dtype=torch.bool, device=dev)
        self._pose_indices = torch.as_tensor(env.pose_indices, dtype=torch.long, device=dev)
        self._leg_q_indices = [env.robot.get_joint(name).qs_idx_local[0] for name in env.leg_joints]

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

    def is_step_up_sliding(self):
        """Envs currently inside the bounded step-climb zone allowed to slide chassis & rotate legs 360-deg to stand up."""
        if not self.allow_body_slide or self.step_up_surface < 0:
            return torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.env.device)
        pos_x = self.env.robot.get_pos()[:, 0]
        in_zone = (pos_x >= -0.15) & (pos_x <= 0.85)
        return self.is_step_up() & (self.su_speed > 0.25) & in_zone & (self.su_upright_clear_s < 0.30) & (self.su_slide_timer <= 3.20)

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
            self.su_max_x[su_ids] = spawn_x
            self.su_max_wheel_z[su_ids] = 0.0
            self.su_standup_spawn[su_ids] = False
            self.su_belly_timer[su_ids] = 0.0
            self.su_upright_clear_s[su_ids] = 0.0
            self.su_slide_timer[su_ids] = 0.0
            self.su_max_wrap_rad[su_ids] = 0.0
            self.su_rescue_active[su_ids] = False

        return height

    def apply_standup_starts(self, ids, qpos):
        """Spawn climb-speed step-up envs across the full 3-stage overhead-flip-to-standup trajectory."""
        env = self.env
        if not self.active or not env.auto_commands or self.standup_spawn_prob <= 0.0:
            return
        su_mask = self.is_step_up(ids)
        if not su_mask.any():
            return
        su_rows = su_mask.nonzero(as_tuple=True)[0]
        su_ids = ids[su_rows]
        climb = self.su_speed[su_ids] > 0.25
        pick = climb & (torch.rand(su_ids.numel(), device=env.device) < self.standup_spawn_prob)
        if not pick.any():
            return
        rows = su_rows[pick]
        sel_ids = su_ids[pick]
        m = sel_ids.numel()
        dev = env.device
        # 3-stage zero-penetration backwards-chaining curriculum along the 180-deg overhead leg flip:
        #   Stage A (50%): chassis firmly on step deck, legs trailing behind (83..135 deg) -> MUST flip overhead!
        #   Stage B (25%): legs swinging up & over the top (135..235 deg)
        #   Stage C (25%): legs arrived in front of chassis ready to touch down & stand up (235..335 deg, z-lifted for 0 penetration)
        u_stage = torch.rand(m, device=dev)
        stage_a = u_stage < 0.50
        stage_b = (u_stage >= 0.50) & (u_stage < 0.75)
        stage_c = u_stage >= 0.75
        spawn_x = 0.16 + torch.rand(m, device=dev) * 0.18
        theta = torch.where(
            stage_a,
            1.45 + torch.rand(m, device=dev) * 0.90,
            torch.where(stage_b, 2.35 + torch.rand(m, device=dev) * 1.75, 4.10 + torch.rand(m, device=dev) * 1.75),
        )
        # In Stage C (front touchdown -> standup), initialize at compact height and lift base_z so knee clears step top cleanly
        if stage_c.any():
            c_rows = rows[stage_c]
            c_h = 0.18 + torch.rand(c_rows.numel(), device=dev) * 0.06
            qpos[c_rows[:, None], self._pose_indices[None, :]] = env._poses(c_h)
        h_step = self.su_height[sel_ids]
        # Geometry verified via MuJoCo: knee reaches -0.051m below base_z=+0.028 for theta in [240..335 deg], so lift base_z by +0.062m there
        base_z = torch.where(stage_c, h_step + 0.090, h_step + 0.028)
        qpos[rows, env.base_xy[0]] = spawn_x
        qpos[rows, env.pose_indices[0]] = base_z
        # Apply exact rigid rotation to (hip, hipknee) so closed-chain knee/spring closure error remains 0.00 mm
        for j, q_idx in enumerate(self._leg_q_indices):
            qpos[rows, q_idx] += theta * env.leg_direction[j]
        env.spawn_x[sel_ids] = spawn_x
        self.su_standup_spawn[sel_ids] = True
        self.su_rescue_active[sel_ids] = True
        self.su_approached[sel_ids] = True
        self.su_prev_x[sel_ids] = spawn_x
        self.su_max_x[sel_ids] = spawn_x
        self.su_max_wheel_z[sel_ids] = 0.0
        self.su_max_wrap_rad[sel_ids] = theta.clamp_max(5.85)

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
            # Front tip/plate is ~0.29m ahead of wheels, so approach zone starts by x=-0.45m
            near = wheel_x.amax(dim=1) >= -0.45
            self.su_approached |= su & near
            on_upper = (wheel_x >= -0.02) & (wheel_bot_z >= self.su_height[:, None] - 0.015) & loaded
            on_lower = (wheel_x < -0.04) & (wheel_bot_z <= 0.025) & loaded
            self.su_ever_upper |= su & on_upper.any(dim=1)
            body_high_enough = pos[:, 2] >= self.su_height + 0.13
            upright_now = (env.pitch_deg.abs() <= 16.0) & (env.posture[:, 0] <= 12.0)
            cleared_upright = on_upper.all(dim=1) & (pos[:, 0] >= 0.30) & body_high_enough & upright_now
            self.su_cleared |= su & cleared_upright
            self.su_upright_clear_s = torch.where(
                su & self.su_cleared & on_upper.all(dim=1) & upright_now,
                self.su_upright_clear_s + dt,
                torch.zeros_like(self.su_upright_clear_s),
            )
            on_belly = su & (pos[:, 0] > -0.10) & (pos[:, 2] < self.su_height + 0.11) & ~on_upper.all(dim=1)
            self.su_belly_timer = torch.where(on_belly, self.su_belly_timer + dt, torch.zeros_like(self.su_belly_timer))
            in_slide_zone = su & (self.su_speed > 0.25) & (pos[:, 0] >= -0.15) & (pos[:, 0] <= 0.85) & (self.su_upright_clear_s < 0.30)
            self.su_slide_timer = torch.where(in_slide_zone, self.su_slide_timer + dt, self.su_slide_timer)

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

        # Plate contact impulse penalty (strict on step_down/flat; high-impact slam only during step_up body-slide)
        plate_w = float(self.cfg["plate_contact_impulse_weight"])
        if plate_w > 0.0 and env.plate_links:
            plate_f = contact[:, env.plate_links].norm(dim=-1).amax(dim=1).nan_to_num(0.0)
            sliding = self.is_step_up_sliding()
            thresh = torch.where(sliding, torch.full_like(plate_f, 80.0), torch.full_like(plate_f, 3.0))
            denom = torch.where(sliding, torch.full_like(plate_f, 120.0), torch.full_like(plate_f, 25.0))
            plate_excess = (plate_f - thresh).clamp_min(0.0)
            reward -= plate_w * (plate_excess / denom).clamp_max(4.0)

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
            low_cmd = self.su_speed <= 0.25

            # Climbable commands always keep climbing incentive; low-speed commands transition to safe exit on stall
            climbing = su & ~self.su_released & (env.goals[:, 0] > 0.05) & (~low_cmd | ~self.su_stalled)
            near_climb = climbing & (wheel_x.amax(dim=1) >= -0.65) & ~self.su_cleared
            relax_height |= near_climb

            # Non-farmable potential-based progress (only rewards NEW max_x and NEW max_wheel_z!)
            h_norm = self.su_height.clamp_min(0.04)
            clamped_x = pos[:, 0].clamp(-0.55, 0.55)
            prev_max_x = self.su_max_x.clamp(-0.55, 0.55)
            dx_new = (clamped_x - prev_max_x).clamp_min(0.0)
            max_z_cap = (self.su_height + 0.35) if self.allow_body_slide else 0.30
            wheel_mean_z = torch.minimum(wheel_bot_z.clamp_min(0.0), max_z_cap[:, None] if self.allow_body_slide else torch.full_like(wheel_bot_z, 0.30)).mean(dim=1)
            dz_new = (wheel_mean_z - self.su_max_wheel_z).clamp_min(0.0)
            self.su_max_x = torch.where(su, torch.maximum(self.su_max_x, pos[:, 0]), self.su_max_x)
            self.su_max_wheel_z = torch.where(su, torch.maximum(self.su_max_wheel_z, wheel_mean_z), self.su_max_wheel_z)

            prog_w = float(self.cfg["step_up_progress_weight"])
            if prog_w > 0.0:
                # One-time climb progress (divided by dt so net episode return is scale-invariant & non-farmable)
                potential_gain = (5.5 * dx_new + 8.0 * (dz_new / h_norm)) / dt
                # Active wheel lift strictly above floor (> 15mm, zero when resting on lower floor)
                active_lift = ((wheel_bot_z.clamp_min(0.0) - 0.015).clamp_min(0.0) / h_norm[:, None]).clamp(0.0, 1.3).mean(dim=1)
                # Upward jump / standup impulse reward when blocked at step wall or rising from belly on step
                wall_blocked = ~low_cmd & self.su_approached & (lin_vel[:, 0] < 0.30) & (pos[:, 0] < 0.35) & (pos[:, 2] < self.su_height + 0.16)
                jump_up = torch.where(wall_blocked, lin_vel[:, 2].clamp(0.0, 2.0), zero)
                # Strong stall / lazy-belly penalties on climbable commands so resting on step without standing up is negative
                climb_stall_pen = (~low_cmd & (self.su_stall_timer > 0.25) & (pos[:, 0] < 0.25)).float()
                belly_pen = (~low_cmd & (self.su_belly_timer > 0.30)).float()
                # Primary real-robot climb shaping (chassis onto step -> actively RETRACT legs to clear top -> plant & stand):
                # Discourage futile tire spinning against the smooth vertical face while rewarding leg compression over the lip.
                hip_pos = torch.stack([h.get_anchor_pos() for h in env.hips], dim=1)
                rel_w = (wheels - hip_pos).contiguous()
                leg_len = rel_w.norm(dim=-1).mean(dim=1)
                retract_zone = ~low_cmd & (pos[:, 0] >= -0.06) & ~self.su_cleared & ~on_upper.all(dim=1) & ~self.su_rescue_active
                retract_score = ((0.24 - leg_len) / 0.08).clamp(0.0, 1.0)
                wheel_above_step = (wheel_bot_z >= self.su_height[:, None] - 0.010).float().mean(dim=1)
                wheel_over_edge = (wheel_x >= 0.01).float().mean(dim=1)
                wall_spin_pen = torch.where(
                    retract_zone & (wheel_x.amin(dim=1) < 0.01) & (wheel_bot_z.amin(dim=1) < self.su_height - 0.015),
                    (wheel_lin_v.mean(dim=1) - 0.50).clamp(0.0, 3.0),
                    zero,
                )
                wrap_progress = torch.where(
                    ~low_cmd & (pos[:, 0] >= -0.06) & ~self.su_cleared,
                    2.2 * torch.where(retract_zone, retract_score, zero)
                    + 2.0 * wheel_above_step
                    + 2.8 * (wheel_above_step * wheel_over_edge)
                    - 1.0 * wall_spin_pen,
                    zero,
                )
                # Fallback-only overhead 180-deg locked-knee leg-flip guidance:
                # Preserves fast retract-and-plant climbing as the primary strategy; activates ONLY when the chassis has
                # already dropped onto the step deck with legs trailing behind (or from fallback standup starts).
                overhead_bonus = zero
                rescue_must_finish_flip = torch.zeros_like(su)
                if self.allow_body_slide:
                    q_w = quat[:, None, :].expand(-1, 2, -1).contiguous()
                    rel_body = inv_transform_by_quat(rel_w, q_w)
                    phi_wrap = torch.remainder(torch.atan2(-rel_body[..., 0], -rel_body[..., 2]), tau).mean(dim=1)
                    on_deck_unsettled = ~low_cmd & (pos[:, 0] >= -0.02) & ~self.su_cleared & ~on_upper.all(dim=1)
                    dropped_trailing = (
                        on_deck_unsettled
                        & (pos[:, 0] >= 0.02)
                        & (pos[:, 2] < self.su_height + 0.10)
                        & (phi_wrap >= 1.25)
                        & (phi_wrap <= 4.20)
                    )
                    self.su_rescue_active |= su & dropped_trailing
                    rescue_on = on_deck_unsettled & self.su_rescue_active
                    # Initialize su_max_wrap_rad at the moment fallback engages so it cannot farm the initial offset
                    first_enter = dropped_trailing & (self.su_max_wrap_rad == 0.0)
                    self.su_max_wrap_rad = torch.where(first_enter, phi_wrap, self.su_max_wrap_rad)
                    # Monotonic non-farmable wrap progress along the overhead arc (80..338 deg)
                    d_wrap = phi_wrap - self.su_max_wrap_rad
                    valid_adv = rescue_on & (d_wrap > 0.0) & (d_wrap < 1.0) & (phi_wrap <= 5.90)
                    d_wrap_new = torch.where(valid_adv, d_wrap, zero)
                    self.su_max_wrap_rad = torch.where(valid_adv, phi_wrap, self.su_max_wrap_rad)
                    # Unified hip angular velocity (>0 means rotating backward->up->overhead->front)
                    leg_vel = env.robot.get_dofs_velocity(env.leg_dofs) * env.leg_direction
                    hip_vel_u = 0.5 * (leg_vel[:, 0] + leg_vel[:, 1])
                    # Gentle knee-lock shaping while swinging overhead (70..250 deg)
                    cur_leg = env.robot.get_dofs_position(env.leg_dofs)
                    nom_leg = env._poses(env.commands[:, 2])[:, env.leg_columns]
                    d_leg = (cur_leg - nom_leg) * env.leg_direction
                    d_leg = d_leg - tau * torch.round(d_leg / tau)
                    diff_l = d_leg[:, 2] - d_leg[:, 0]
                    diff_l = (diff_l - tau * torch.round(diff_l / tau)).abs()
                    diff_r = d_leg[:, 3] - d_leg[:, 1]
                    diff_r = (diff_r - tau * torch.round(diff_r / tau)).abs()
                    knee_lock = torch.exp(-((0.5 * (diff_l + diff_r)) / 0.35).square())
                    in_overhead_arc = rescue_on & (phi_wrap >= 1.15) & (phi_wrap <= 4.35)
                    # Controlled forward-wrap velocity reward (target ~3.5 rad/s) & reverse-pull penalty inside rescue arc
                    wrap_vel_rew = (hip_vel_u / 3.5).clamp(0.0, 1.0)
                    rev_pull_pen = (-hip_vel_u - 0.35).clamp(0.0, 4.0)
                    # Front touchdown sector (235..345 deg): guide smooth landing & suppress nose-up backflip (pitch < -25 deg)
                    in_front_land = rescue_on & (phi_wrap >= 4.10) & (phi_wrap <= 6.05)
                    backflip_pen = ((-env.pitch_deg - 25.0).clamp_min(0.0) / 20.0).square().clamp_max(4.0)
                    # Once in rescue mode, require completing the overhead arc (>= 255 deg) before unlocking standing bonus
                    rescue_must_finish_flip = self.su_rescue_active & (self.su_max_wrap_rad < 4.45)
                    # After overhead flip lands on deck (su_max_wrap_rad >= 4.45), strongly penalize backing off the cliff
                    # so the robot levels its pitch on the deck (via leg tuck / small reverse) instead of reversing off x<0!
                    post_flip = self.su_rescue_active & (self.su_max_wrap_rad >= 4.45) & ~self.su_cleared
                    backoff_pen = torch.where(
                        post_flip & (pos[:, 0] < 0.24),
                        4.0 * (-lin_vel[:, 0]).clamp(0.0, 1.5) + 3.0 * (pos[:, 0] < 0.02).float(),
                        zero,
                    )
                    stay_on_deck_bonus = torch.where(
                        post_flip & on_upper.all(dim=1) & (pos[:, 0] >= 0.22),
                        3.5 * torch.exp(-(env.pitch_deg / 22.0).square()),
                        zero,
                    )
                    overhead_bonus = (
                        4.0 * (d_wrap_new / dt)
                        + torch.where(in_overhead_arc, 1.4 * knee_lock + 1.5 * wrap_vel_rew - 1.2 * rev_pull_pen, zero)
                        + torch.where(in_front_land, 2.5 - 2.5 * backflip_pen, zero)
                        + stay_on_deck_bonus
                        - backoff_pen
                    )
                climb_term = (
                    potential_gain + 2.5 * active_lift + 1.5 * jump_up + wrap_progress + overhead_bonus
                    - 2.5 * climb_stall_pen - 2.0 * belly_pen
                )
                reward += prog_w * torch.where(near_climb, climb_term.nan_to_num(0.0), zero)
                # Continuous reward ONLY for actually getting wheels onto the upper deck, standing tall, and clearing the step
                upper_count = on_upper.float().sum(dim=1)
                stand_height = ((pos[:, 2] - self.su_height - 0.03) / 0.16).clamp(0.0, 1.0)
                upright = torch.exp(-(gravity[:, 0] / 0.22).square()) * torch.exp(-(gravity[:, 1] / 0.18).square())
                support_term = (
                    1.5 * upper_count
                    + upright * (2.5 * upper_count + 6.0 * on_upper.all(dim=1).float() * stand_height + 8.0 * self.su_cleared.float())
                )
                # Suppress premature standing reward in fallback mode until overhead flip actually reaches front sector
                reward += prog_w * torch.where(climbing & ~rescue_must_finish_flip, support_term.nan_to_num(0.0), zero)

            # Safe-exit regime: low-speed stall or mid-approach throttle release (no safe-harbor arbitrage on climb speeds)
            safe_stall = su & low_cmd & self.su_stalled & ~self.su_released
            # Stall Case A: stuck at lower level -> stop pushing forward, hold calm upright balance
            lower_stall = safe_stall & ~self.su_ever_upper
            # Stall Case B: partially climbed & stuck -> controlled retreat to lower floor, then stop
            partial_retreat = safe_stall & self.su_ever_upper & ~self.su_retreat_done
            partial_settled = safe_stall & self.su_ever_upper & self.su_retreat_done

            hold_still = lower_stall | partial_settled | (su & self.su_released)
            override_mask |= hold_still | partial_retreat
            override_val = torch.where(partial_retreat, torch.full_like(override_val, -0.25), override_val)
            override_val = torch.where(hold_still, torch.zeros_like(override_val), override_val)

            exit_w = float(self.cfg["step_up_safe_exit_weight"])
            if exit_w > 0.0:
                upright = torch.exp(-(gravity[:, 0] / 0.10).square()) * torch.exp(-(gravity[:, 1] / 0.12).square())
                calm_v = torch.exp(-(lin_vel[:, :2].norm(dim=1) / 0.08).square())
                calm_w = torch.exp(-(wheel_lin_v.abs().mean(dim=1) / 0.12).square())
                push_pen = (wheel_lin_v.mean(dim=1) - 0.08).clamp_min(0.0).square()
                lean_pen = (gravity[:, 0].abs() - 0.10).clamp_min(0.0).square() * 12.0
                hold_term = upright * (0.7 * calm_v + 0.7 * calm_w + 0.4 * on_lower.all(dim=1).float()) - 1.5 * push_pen - lean_pen
                reward += exit_w * torch.where(hold_still, hold_term.nan_to_num(0.0), zero)
                retreat_prog = (-lin_vel[:, 0]).clamp(0.0, 0.40) / 0.25
                retreat_term = upright * (0.8 * retreat_prog + 0.6 * on_lower.float().mean(dim=1))
                reward += exit_w * torch.where(partial_retreat, retreat_term.nan_to_num(0.0), zero)

        reward = torch.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0)
        return reward, override_mask, override_val, relax_height
