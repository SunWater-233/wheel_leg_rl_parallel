"""SCUT Wheelbipe V14 Rough-v1 rewards for the Genesis robots."""

from math import cos, sin, tau

import torch
from genesis.utils.geom import inv_transform_by_quat
from torch.nn.functional import smooth_l1_loss

from configs.experiment import MAX_FORWARD_ACCELERATION
from tasks.commands.special_mode import precision_turn

CONTACT_TIME_TOLERANCE = 1e-6


class BrakingPitchCost:
    """Track commanded stops through the speed ramp and the subsequent recovery."""

    def __init__(self, commands, settings, dt):
        self.settings = settings
        self.dt = dt
        self.previous_forward = torch.zeros_like(commands[:, 0])
        self.reference_forward = torch.zeros_like(commands[:, 0])
        self.direction = torch.zeros_like(self.previous_forward)
        self.recovery_elapsed = torch.zeros_like(self.previous_forward)
        self.distance_error = torch.zeros_like(self.previous_forward)
        self.was_unloaded = torch.zeros_like(self.previous_forward, dtype=torch.bool)

    def reset(self, ids):
        self.previous_forward[ids] = 0.0
        self.reference_forward[ids] = 0.0
        self.direction[ids] = 0.0
        self.recovery_elapsed[ids] = 0.0
        self.distance_error[ids] = 0.0
        self.was_unloaded[ids] = False

    def __call__(self, forward, goal, measured_forward, pitch_projection, pitch_rate, eligible, *, suspended=None):
        cfg = self.settings
        brake_eligible = eligible if suspended is None else eligible | suspended
        stop_requested = brake_eligible & (goal.abs() <= cfg["zero_speed"])
        max_step = MAX_FORWARD_ACCELERATION * self.dt
        recontact = (
            bool(cfg.get("recontact_trigger", False))
            & stop_requested
            & eligible
            & self.was_unloaded
            & (measured_forward.abs() >= cfg["start_speed"])
        )
        recontact_start = recontact & (self.direction == 0.0)
        recontact_reseed = recontact & (
            recontact_start | ((measured_forward * self.direction) > (self.reference_forward * self.direction))
        )
        base_ref = torch.where(recontact_reseed, measured_forward, self.reference_forward)
        slewed_ref = base_ref + (forward - base_ref).clamp(-max_step, max_step)
        next_ref = torch.where(stop_requested, slewed_ref, forward)
        reference_speed = next_ref.abs()
        previous_speed = self.reference_forward.abs()
        start = (stop_requested & (self.direction == 0.0) & (previous_speed >= cfg["start_speed"])
                 & (reference_speed < previous_speed))
        direction = torch.where(start, self.reference_forward.sign(), self.direction)
        direction = torch.where(recontact_start, measured_forward.sign(), direction)
        direction = direction.masked_fill(~stop_requested, 0.0)
        self.previous_forward.copy_(forward)
        self.reference_forward.copy_(next_ref)

        recovering = (direction != 0.0) & (reference_speed <= cfg["zero_speed"])
        elapsed = torch.where(recontact, 0.0, self.recovery_elapsed)
        self.recovery_elapsed.copy_(torch.where(recovering, elapsed + self.dt * eligible, 0.0))
        active = (direction != 0.0) & (self.recovery_elapsed <= cfg["recovery_seconds"])
        self.direction.copy_(direction.masked_fill(~active, 0.0))
        if suspended is not None:
            self.was_unloaded.copy_(suspended)
        else:
            self.was_unloaded.zero_()

        # Integrate travel along the commanded braking direction against the slew-limited reference.
        measured_speed = (measured_forward * direction).clamp_min(0.0)
        distance_step = (measured_speed - reference_speed) * self.dt
        self.distance_error.copy_(torch.where(active, self.distance_error + distance_step * eligible, 0.0))
        excess_distance = (self.distance_error - cfg["distance_tolerance"]).clamp_min(0.0)
        zero = torch.zeros_like(forward)
        rate_cost = smooth_l1_loss(pitch_rate / cfg["pitch_rate_scale"], zero, reduction="none")
        pitch_cost = smooth_l1_loss(pitch_projection / cfg["recovery_pitch_scale"], zero, reduction="none")
        speed_cost = smooth_l1_loss(measured_forward / cfg["recovery_speed_scale"], zero, reduction="none")
        distance_cost = smooth_l1_loss(excess_distance / cfg["distance_scale"], zero, reduction="none")
        recovery_cost = cfg["recovery_pitch_weight"] * pitch_cost + cfg["recovery_speed_weight"] * speed_cost
        return (active & eligible) * (
            cfg["pitch_rate_weight"] * rate_cost
            + recovering * recovery_cost
            + cfg["distance_weight"] * distance_cost
        )


class FlatStartStopCost:
    """Measure longitudinal travel relative to the launch or parking point."""

    def __init__(self, commands, settings, dt):
        self.settings = settings
        self.dt = dt
        self.position = commands.new_zeros((len(commands), 2))
        self.heading = torch.zeros_like(self.position)
        self.launch_direction = torch.zeros_like(commands[:, 0])
        self.launch_elapsed = torch.zeros_like(self.launch_direction)
        self.parked = torch.zeros_like(self.launch_direction, dtype=torch.bool)
        self.last_travel = torch.zeros_like(self.launch_direction)

    def reset(self, ids):
        self.launch_direction[ids] = 0.0
        self.launch_elapsed[ids] = 0.0
        self.parked[ids] = False
        self.last_travel[ids] = 0.0

    def __call__(self, xy, yaw, goal, forward_speed, pitch_rate, parked_request, launch_request, grounded):
        cfg = self.settings
        direction = goal.sign().masked_fill(~launch_request, 0.0)
        launching = direction != 0
        start_launch = launching & (direction != self.launch_direction)
        self.launch_direction.copy_(direction)
        self.launch_elapsed.copy_(torch.where(start_launch | ~launching, 0.0, self.launch_elapsed + self.dt))

        start_park = parked_request & ~self.parked & grounded & (forward_speed.abs() <= cfg["park_entry_speed"])
        self.parked.copy_(parked_request & (self.parked | start_park))
        anchor = start_launch | start_park
        self.position.copy_(torch.where(anchor[:, None], xy, self.position))
        heading = torch.stack((yaw.cos(), yaw.sin()), dim=1)
        self.heading.copy_(torch.where(anchor[:, None], heading, self.heading))

        travel = ((xy - self.position) * self.heading).sum(dim=1)
        self.last_travel.copy_(travel)
        reverse_excess = (-direction * travel - cfg["launch_reverse_tolerance"]).clamp_min(0.0)
        launch_cost = cfg["launch_reverse_weight"] * (reverse_excess / cfg["launch_reverse_scale"]).square()
        zero = torch.zeros_like(travel)
        park_cost = (
            cfg["park_position_weight"]
            * smooth_l1_loss(travel / cfg["park_position_scale"], zero, reduction="none")
            + cfg["park_pitch_rate_weight"]
            * smooth_l1_loss(pitch_rate / cfg["park_pitch_rate_scale"], zero, reduction="none")
        )
        early_launch = launching & (self.launch_elapsed <= cfg["launch_window_seconds"])
        return grounded * (early_launch * launch_cost + self.parked * park_cost)


class ParkingPitchBandCost:
    """Penalize the hardware parking resonance with a causal, unity-gain 7 Hz bandpass."""

    def __init__(self, commands, dt, weight, scale):
        phase = tau * 7.0 * dt
        alpha = sin(phase) / (2.0 * 1.75)  # Q = 1.75 covers the observed 6–8 Hz band.
        self.b0 = alpha / (1.0 + alpha)
        self.a1 = -2.0 * cos(phase) / (1.0 + alpha)
        self.a2 = (1.0 - alpha) / (1.0 + alpha)
        self.z1 = torch.zeros_like(commands[:, 0])
        self.z2 = torch.zeros_like(self.z1)
        self.active = torch.zeros_like(self.z1, dtype=torch.bool)
        self.last_filtered = torch.zeros_like(self.z1)
        self.weight = weight
        self.scale = scale

    def reset(self, ids):
        self.z1[ids] = 0.0
        self.z2[ids] = 0.0
        self.active[ids] = False
        self.last_filtered[ids] = 0.0

    def __call__(self, pitch_rate, gate):
        active = gate > 0.0
        # Initialize the filter at the steady response to the entry sample.
        # A constant rate on entry should produce zero band energy.
        drive = self.b0 * pitch_rate
        filtered = torch.where(self.active & active, drive + self.z1, 0.0)
        self.z1.copy_(torch.where(self.active & active, self.z2 - self.a1 * filtered, -drive))
        self.z2.copy_(-drive - self.a2 * filtered)
        self.active.copy_(active)
        self.last_filtered.copy_(filtered)
        if not self.weight:
            return torch.zeros_like(filtered)
        return self.weight * gate * smooth_l1_loss(filtered / self.scale, torch.zeros_like(filtered), reduction="none")


class ScutRoughReward:
    def __init__(self, env, *, airborne_minimum_height=None):
        self.env = env
        self.settings = env.cfg["scut_rough_reward"]
        braking = self.settings["braking"]
        self.braking_cost = BrakingPitchCost(env.commands, braking, env.control_dt) if braking["enabled"] else None
        flat = self.settings["flat_start_stop"]
        enabled = any(flat[key] for key in (
            "launch_reverse_weight", "park_position_weight", "park_pitch_rate_weight", "park_pitch_band_weight",
            "park_calm_bonus_weight",
        ))
        self.flat_start_stop_cost = FlatStartStopCost(env.commands, flat, env.control_dt) if enabled else None
        self.park_pitch_band_cost = None
        if flat["park_pitch_band_weight"] or flat.get("park_calm_bonus_weight", 0.0):
            self.park_pitch_band_cost = ParkingPitchBandCost(
                env.commands, env.control_dt, flat["park_pitch_band_weight"], flat["park_pitch_band_scale"],
            )
        self.previous_actions = torch.zeros_like(env.last_actions)
        self.previous_joint_velocity = torch.zeros_like(env.last_actions)
        self.nonwheel_links = [i for i in range(env.robot.n_links) if i not in env.wheel_links]
        guide_set = set(getattr(env, "guide_links", ()))
        self.nonwheel_nonguide_links = [i for i in self.nonwheel_links if i not in guide_set]
        base_idx = env.robot.get_link("base_link").idx_local if hasattr(env.robot, "get_link") else -1
        self.turret_only_links = [i for i in getattr(env, "body_links", ()) if i != base_idx]
        self.minimum_body_clearance = airborne_minimum_height
        if self.minimum_body_clearance is not None:
            self.air_time = env.commands.new_zeros(env.num_envs)
            self.wheel_contact_time = env.commands.new_zeros((env.num_envs, 2))
            self.body_contact_time = torch.zeros_like(self.air_time)
            self.knee_dofs = env._dofs(("knee_L", "knee_R"))
            lower, upper = env.robot.get_dofs_limit(self.knee_dofs)
            airborne = self.settings["airborne"]
            margin = airborne["knee_margin_fraction"] * (upper - lower)
            self.knee_lower = lower + margin
            self.knee_upper = upper - margin
            radius = airborne["body_clearance_scan_radius"]
            scan_axis = env.commands.new_tensor((-radius, 0.0, radius))
            xy = torch.cartesian_prod(scan_axis, scan_axis)
            self.scanner_offsets = torch.cat((xy, torch.zeros_like(xy[:, :1])), dim=1)

    def reset(self, ids):
        if self.braking_cost is not None:
            self.braking_cost.reset(ids)
        if self.flat_start_stop_cost is not None:
            self.flat_start_stop_cost.reset(ids)
        if self.park_pitch_band_cost is not None:
            self.park_pitch_band_cost.reset(ids)
        self.previous_actions[ids] = 0.0
        self.previous_joint_velocity[ids] = 0.0
        if self.minimum_body_clearance is not None:
            self.air_time[ids] = 0.0
            self.wheel_contact_time[ids] = 0.0
            self.body_contact_time[ids] = 0.0

    def _motion_cost(self, actions, joint_velocity, wheels, quat, park_gate=None, sliding=None):
        env = self.env
        cfg = self.settings["motion"]
        action_delta = actions - env.last_actions
        prev_delta = env.last_actions - self.previous_actions
        has_slide = sliding is not None and sliding.any()
        if has_slide:
            # Leg position targets are periodic mod 2*pi; wrap leg deltas on S^1 during 360-deg overhead swing
            # so crossing +/-pi is scored by its true angular increment instead of a false 2*pi jump.
            period = tau / env.leg_action_scale
            s_mask = sliding[:, None]
            d1_leg = action_delta[:, :4]
            d1_leg_wrap = d1_leg - period * torch.round(d1_leg / period)
            p1_leg = prev_delta[:, :4]
            p1_leg_wrap = p1_leg - period * torch.round(p1_leg / period)
            action_delta = torch.cat((torch.where(s_mask, d1_leg_wrap, d1_leg), action_delta[:, 4:]), dim=1)
            prev_delta = torch.cat((torch.where(s_mask, p1_leg_wrap, p1_leg), prev_delta[:, 4:]), dim=1)
        d2_action = action_delta - prev_delta
        curvature = d2_action.square()
        acceleration = ((joint_velocity - self.previous_joint_velocity) / env.control_dt).square()
        velocity = joint_velocity.square()
        self.previous_actions.copy_(env.last_actions)
        self.previous_joint_velocity.copy_(joint_velocity)

        wheel_separation = (wheels[:, 0] - wheels[:, 1]).contiguous()
        wheel_gap = inv_transform_by_quat(wheel_separation, quat)[:, 0].abs()
        leg_curv_scale = torch.where(sliding, 0.30, 1.0) if has_slide else 1.0
        leg_acc_scale = torch.where(sliding, 0.25, 1.0) if has_slide else 1.0
        leg_vel_scale = torch.where(sliding, 0.15, 1.0) if has_slide else 1.0
        cost = (
            cfg["action_delta_weight"] * action_delta.square().sum(dim=1)
            + cfg["leg_action_curvature_weight"] * leg_curv_scale * curvature[:, :4].sum(dim=1)
            + cfg["wheel_action_curvature_weight"] * curvature[:, 4:].sum(dim=1)
            + cfg["leg_acceleration_weight"] * leg_acc_scale * acceleration[:, :4].sum(dim=1)
            + cfg["wheel_acceleration_weight"] * acceleration[:, 4:].sum(dim=1)
            + cfg["leg_velocity_weight"] * leg_vel_scale * velocity[:, :4].sum(dim=1)
            + cfg["wheel_velocity_weight"] * velocity[:, 4:].sum(dim=1)
            + cfg["wheel_gap_threshold_weight"] * (wheel_gap > cfg["wheel_gap_threshold"]).float()
            + (cfg["wheel_gap_scale"] * wheel_gap).square()
        )
        diff_curv_weight = cfg.get("leg_diff_curvature_weight", 0.0)
        if diff_curv_weight > 0.0:
            # Left=(0, 2) vs Right=(1, 3) in V0.2 LEG_JOINTS order; preserves symmetric pitch/height maneuvers.
            diff_curv = 0.5 * (d2_action[:, (0, 2)] - d2_action[:, (1, 3)])
            cost = cost + diff_curv_weight * diff_curv.square().sum(dim=1)
        if park_gate is not None:
            park = self.settings["flat_start_stop"]
            cost += park_gate * (
                park["park_leg_curvature_weight"] * curvature[:, :4].sum(dim=1)
                + park["park_wheel_curvature_weight"] * curvature[:, 4:].sum(dim=1)
            )
        overflow_weight = cfg["leg_action_overflow_weight"]
        if overflow_weight > 0.0:
            su_dec = getattr(env, "step_up_decoder", None)
            if su_dec is not None and su_dec.enabled:
                scaled = actions[:, :4] * su_dec.leg_action_scale
                hip_lo, hip_hi = su_dec.hip_offset_bounds
                hk_lo, hk_hi = su_dec.hipknee_offset_bounds
                hip_ex = (hip_lo - scaled[:, 0:2]).clamp_min(0.0) + (scaled[:, 0:2] - hip_hi).clamp_min(0.0)
                hk_ex = (hk_lo - scaled[:, 2:4]).clamp_min(0.0) + (scaled[:, 2:4] - hk_hi).clamp_min(0.0)
                overflow = (torch.cat((hip_ex, hk_ex), dim=1) / 0.20).square().sum(dim=1)
            else:
                scale = env.leg_action_scale
                hard_limit_rad = getattr(env, "leg_offset_limit", 0.35)
                flat_limit_rad = cfg.get("flat_leg_offset_limit", 0.0)
                if flat_limit_rad > 0.0:
                    if has_slide:
                        limit_rad = torch.where(sliding, hard_limit_rad, flat_limit_rad)[:, None]
                    else:
                        limit_rad = flat_limit_rad
                    # Normalize excess to baseline 0.20 rad units so overflow_weight preserves physical stiffness.
                    overflow = ((actions[:, :4].abs() * scale - limit_rad).clamp_min(0.0) / 0.20).square().sum(dim=1)
                else:
                    leg_limit = hard_limit_rad / scale
                    overflow = (actions[:, :4].abs() - leg_limit).clamp_min(0.0).square().sum(dim=1)
            cost = cost + overflow_weight * overflow
        return cost

    def measure_clearance(self, fallback):
        env = self.env
        base_pos = env.robot.get_pos()
        ground = env.ground_height_at(base_pos[:, None] + self.scanner_offsets)
        valid = torch.isfinite(ground)
        ground_mean = ground.masked_fill(~valid, 0.0).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        return torch.where(valid.any(dim=1), base_pos[:, 2] - ground_mean, fallback)

    def _airborne(self, wheels, contact, wheel_force):
        env = self.env
        cfg = self.settings["airborne"]
        dt = env.control_dt
        wheel_clearance = wheels[..., 2] - env.ground_height_at(wheels) - env.wheel_radius
        # Map the body-height gate to the V0.2 stance. Keep SCUT's stair exclusion and bounce-tolerant exit timer.
        enter = (env.body_clearance > self.minimum_body_clearance + cfg["body_clearance_margin"])
        enter &= (wheel_clearance > cfg["wheel_clearance_threshold"]).all(dim=1)
        enter &= (wheel_force < cfg["liftoff_wheel_force_threshold"]).all(dim=1)
        high_stairs = getattr(env, "high_stair_surfaces", None)
        if high_stairs is not None:
            enter &= ~high_stairs[env.surface]
        stairs_task = getattr(env, "stairs_task", None)
        if stairs_task is not None and stairs_task.active:
            enter &= ~stairs_task.is_step_up()
        active = self.air_time > 0.0
        wheel_near_ground = wheel_clearance + env.wheel_radius < cfg["landing_wheel_center_height"]
        wheel_loaded = (wheel_force > cfg["landing_wheel_force_threshold"]) & wheel_near_ground
        body_loaded = (contact[:, self.nonwheel_links].norm(dim=-1) > cfg["body_contact_force_threshold"]).any(dim=1)
        held_wheel_time = torch.where(active[:, None] & wheel_near_ground, self.wheel_contact_time, 0.0)
        self.wheel_contact_time.copy_(torch.where(active[:, None] & wheel_loaded, held_wheel_time + dt, held_wheel_time))
        self.body_contact_time.copy_(torch.where(active & body_loaded, self.body_contact_time + dt, 0.0))
        wheel_time = self.wheel_contact_time.amax(dim=1)
        finished = (
            (wheel_time >= cfg["wheel_contact_end_seconds"] - CONTACT_TIME_TOLERANCE)
            | (self.body_contact_time >= cfg["body_contact_end_seconds"] - CONTACT_TIME_TOLERANCE)
            | (self.air_time >= cfg["max_airborne_seconds"] - dt)
            | (high_stairs[env.surface] if high_stairs is not None else False)
            | (stairs_task.is_step_up() if (stairs_task is not None and stairs_task.active) else False)
        )
        airborne = enter | (active & ~finished)
        self.air_time.copy_(torch.where(airborne, self.air_time + dt, 0.0))
        return airborne, wheel_time

    def _airborne_reward(self, airborne, wheel_time, offsets, quat, forward, lin_vel, wheel_vel, wheel_torque):
        env = self.env
        cfg = self.settings["airborne"]
        contact_transition = cfg["wheel_contact_transition_seconds"] - CONTACT_TIME_TOLERANCE
        before_contact = airborne & (wheel_time < contact_transition)
        low_torque = torch.exp(-(wheel_torque.abs().amax(dim=1) / cfg["wheel_torque_scale"]).square())
        # Wheel speeds use the mirror signs from the drive, so forward is positive on both sides.
        direction = forward.sign()
        speed_threshold = cfg["progress_speed_threshold"]
        moving = (forward.abs() > speed_threshold) & (lin_vel[:, 0] * direction > speed_threshold)
        signed_wheel_speed = wheel_vel * env.wheel_direction * direction[:, None]
        wheel_progress = (signed_wheel_speed / cfg["wheel_speed_scale"]).clamp(0.0, 1.0)
        wheel_progress = wheel_progress.amin(dim=1)
        contact_window = (wheel_time >= contact_transition) & (wheel_time < cfg["post_contact_end_seconds"])
        shortly_after_contact = airborne & contact_window

        w, x, y, z = quat.unbind(dim=1)
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y.square() + z.square()))
        longitudinal = offsets[..., 0] * yaw.cos()[:, None] + offsets[..., 1] * yaw.sin()[:, None]
        wheels_below = (offsets[..., 2] < env.wheel_radius - self.minimum_body_clearance).all(dim=1)
        centered = torch.exp(-longitudinal.square() / cfg["centering_width"]).mean(dim=1)
        body_contact_limit = cfg["body_contact_centering_seconds"] - CONTACT_TIME_TOLERANCE
        centering_mask = before_contact & (self.body_contact_time < body_contact_limit) & wheels_below
        knees = env.robot.get_dofs_position(self.knee_dofs)
        knee_overrun = (self.knee_lower - knees).clamp_min(0.0) + (knees - self.knee_upper).clamp_min(0.0)
        return (
            cfg["low_torque_reward_weight"] * before_contact * low_torque
            + cfg["wheel_progress_reward_weight"] * (before_contact & moving) * wheel_progress
            - cfg["landing_wheel_progress_penalty_weight"] * (shortly_after_contact & moving) * (1.0 - wheel_progress)
            + cfg["centering_reward_weight"] * centering_mask * centered
            - cfg["knee_overrun_weight"] * airborne * knee_overrun.sum(dim=1)
        )

    def __call__(self, lin_vel, ang_vel, gravity, contact, fallen, actions):
        env = self.env
        tracking = self.settings["tracking"]
        regularization = self.settings["regularization"]
        joint_velocity = env.robot.get_dofs_velocity(env.action_dofs)
        torque = env.robot.get_dofs_control_force(env.action_dofs)
        wheels = torch.stack([wheel.get_anchor_pos() for wheel in env.wheels], dim=1)
        quat = env.robot.get_quat().contiguous()
        wheel_force = contact[:, env.wheel_links].norm(dim=-1)
        if self.minimum_body_clearance is None:
            airborne = torch.zeros_like(fallen)
        else:
            airborne, wheel_time = self._airborne(wheels, contact, wheel_force)
        in_air = airborne.float()
        nonwheel_force = contact[:, self.nonwheel_links].norm(dim=-1)
        bad_contact = (nonwheel_force > regularization["nonwheel_contact_force_threshold"]).any(dim=1)
        stairs_task = getattr(env, "stairs_task", None)
        if stairs_task is not None and stairs_task.active:
            # Allow protective guide wheels on vertical steps while strictly penalizing main body & plates.
            nonguide_bad = (
                contact[:, self.nonwheel_nonguide_links].norm(dim=-1) > regularization["nonwheel_contact_force_threshold"]
            ).any(dim=1)
            on_stair = stairs_task.is_step_up() | stairs_task.is_step_down()
            bad_contact = torch.where(on_stair, nonguide_bad, bad_contact)
            if stairs_task.allow_body_slide:
                sliding = stairs_task.is_step_up_sliding()
                if sliding.any():
                    turret_bad = (
                        contact[:, self.turret_only_links].norm(dim=-1) > regularization["nonwheel_contact_force_threshold"]
                    ).any(dim=1) if self.turret_only_links else torch.zeros_like(bad_contact)
                    bad_contact = torch.where(sliding, turret_bad, bad_contact)

        forward, yaw = env.commands[:, :2].unbind(dim=1)
        stand = forward.abs() < tracking["forward_deadband"]
        forward_target = forward.masked_fill(stand, 0.0)
        stairs_task = getattr(env, "stairs_task", None)
        stairs_bonus = None
        stairs_relax_height = None
        if stairs_task is not None and stairs_task.active:
            stairs_bonus, override_mask, override_val, stairs_relax_height = stairs_task.reward_and_overrides(
                lin_vel, ang_vel, gravity, contact, wheels, joint_velocity[:, 4:], actions, fallen
            )
            if override_mask.any():
                forward_target = torch.where(override_mask, override_val, forward_target)
                stand = torch.where(override_mask, override_val.abs() < tracking["forward_deadband"], stand)
        yaw_target = yaw
        if not getattr(env, "heading_hold_enabled", False):
            yaw_target = yaw.masked_fill(yaw.abs() < tracking["yaw_deadband"], 0.0)
        gx, gy = gravity[:, :2].unbind(dim=1)
        measured_forward = lin_vel[:, 0] * gravity[:, 1:].norm(dim=1)
        park_gate = None
        park = self.settings["flat_start_stop"]
        if self.flat_start_stop_cost is not None and (
            park["park_leg_curvature_weight"] or park["park_wheel_curvature_weight"] or self.park_pitch_band_cost is not None
        ):
            goal_forward, goal_yaw = env.goals[:, :2].unbind(dim=1)
            parked = (
                self.flat_start_stop_cost.parked & stand & (env.surface == 0) & ~airborne & ~fallen & ~bad_contact
                & (goal_forward.abs() <= tracking["forward_deadband"])
                & (goal_yaw.abs() <= tracking["yaw_deadband"])
                & (contact[:, env.wheel_links, 2] > regularization["unloaded_wheel_force_threshold"]).all(dim=1)
            )
            # Fade added smoothing when velocity, attitude rate, or leg compression calls for active rejection.
            speed_gate = (1.0 - measured_forward.abs() / 0.15).clamp(0.0, 1.0)
            pitch_gate = (1.0 - ang_vel[:, 1].abs() / 0.8).clamp(0.0, 1.0)
            roll_gate = (1.0 - ang_vel[:, 0].abs() / 0.4).clamp(0.0, 1.0)
            leg_compress = (env.commands[:, 2:3] - env.measured_heights).clamp_min(0.0).max(dim=1).values
            height_gate = (1.0 - leg_compress / 0.02).clamp(0.0, 1.0)
            park_gate = parked * speed_gate * pitch_gate * roll_gate * height_gate
        sliding_mask = (
            stairs_task.is_step_up_sliding()
            if (stairs_task is not None and stairs_task.active and stairs_task.allow_body_slide)
            else None
        )
        motion_cost = self._motion_cost(actions, joint_velocity, wheels, quat, park_gate, sliding=sliding_mask)
        fixed_height_gate = None
        if self.park_pitch_band_cost is not None:
            fixed_height_gate = park_gate * (env.height_rate.abs() <= 0.02)
            motion_cost += self.park_pitch_band_cost(ang_vel[:, 1], fixed_height_gate)
        forward_error = forward_target - measured_forward
        yaw_error = yaw_target - ang_vel[:, 2]
        flat_fast_weight = tracking.get("flat_fast_vx_reward_weight", 0.0)
        flat_fast_pitch_weight = tracking.get("flat_fast_pitch_weight", 0.0)
        flat_fast_reward = 0.0
        if flat_fast_weight or flat_fast_pitch_weight:
            wheels_loaded = contact[:, env.wheel_links, 2] > regularization["unloaded_wheel_force_threshold"]
            flat_fast = (
                (env.surface == 0) & ~airborne & ~fallen & ~bad_contact & wheels_loaded.all(dim=1)
                & (forward_target.abs() >= tracking["flat_fast_min_vx"]) & (yaw_target.abs() <= 0.25)
            )
            flat_fast_reward = flat_fast * flat_fast_weight * torch.exp(
                -forward_error.square() / tracking["flat_fast_vx_error_width"]
            )
        height_error = env.body_clearance - (env.commands[:, 2] + env.body_height_offset)
        if tracking["use_projected_leg_height"]:
            projected_error = env.measured_heights.mean(dim=1) - env.commands[:, 2]
            height_error = torch.where(airborne, height_error, projected_error)
        forward_clip = tracking["forward_error_clip"]
        yaw_clip = tracking["yaw_error_clip"]
        height_clip = tracking["height_error_clip"]
        tilt_scale = tracking["tilt_base_scale"] + tracking["tilt_low_speed_scale"] * torch.exp(
            -forward.square() / tracking["tilt_speed_width"]
        )
        pitch_cost = tracking["pitch_penalty_weight"] * (tilt_scale * gx).square()
        if tracking["ground_pitch_error_weight"] or tracking["ground_pitch_rate_weight"] or flat_fast_pitch_weight:
            pitch_rate = ang_vel[:, 1]
            zero = torch.zeros_like(gx)
            # Resolve small errors near level while retaining a gradient through large excursions.
            angle_error = smooth_l1_loss(gx / tracking["ground_pitch_error_scale"], zero, reduction="none")
            rate_error = smooth_l1_loss(pitch_rate / tracking["ground_pitch_rate_scale"], zero, reduction="none")
            pitch_cost += (tracking["ground_pitch_error_weight"] * angle_error
                           + (~airborne) * tracking["ground_pitch_rate_weight"] * rate_error)
            if flat_fast_pitch_weight:
                pitch_cost += flat_fast * flat_fast_pitch_weight * (angle_error + rate_error)
        roll_cost = tracking["roll_penalty_weight"] * (tilt_scale * gy).square()
        if tracking["flat_roll_error_weight"] or tracking["flat_roll_rate_weight"]:
            flat_grounded = (env.surface == 0) & ~airborne
            zero = torch.zeros_like(gy)
            angle_error = smooth_l1_loss(gy / tracking["flat_roll_error_scale"], zero, reduction="none")
            rate_error = smooth_l1_loss(ang_vel[:, 0] / tracking["flat_roll_rate_scale"], zero, reduction="none")
            roll_cost += flat_grounded * (tracking["flat_roll_error_weight"] * angle_error
                                          + tracking["flat_roll_rate_weight"] * rate_error)

        upright_scale = tracking["forward_upright_pitch_scale"]
        if upright_scale > 0.0:
            if sliding_mask is not None and sliding_mask.any():
                eff_upright = torch.where(sliding_mask, max(upright_scale, 0.55), upright_scale)
                forward_upright_gate = torch.exp(-(gx / eff_upright).square())
            else:
                forward_upright_gate = torch.exp(-(gx / upright_scale).square())
        else:
            forward_upright_gate = 1.0
        if tracking["vel_height_gate_enabled"]:
            full_error = tracking["vel_height_gate_full_error"]
            zero_error = tracking["vel_height_gate_zero_error"]
            abs_height_error = height_error.abs()
            band = zero_error - full_error
            if band <= 0.0:
                vel_height_gate = (abs_height_error <= full_error).to(height_error.dtype)
            else:
                vel_height_gate = ((zero_error - abs_height_error) / band).clamp(0.0, 1.0)
            bypass_gate = airborne
            if tracking.get("vel_height_gate_flat_only", False):
                bypass_gate = bypass_gate | (env.surface != 0)
            if stairs_relax_height is not None:
                bypass_gate = bypass_gate | stairs_relax_height
            vel_height_gate = torch.where(bypass_gate, torch.ones_like(vel_height_gate), vel_height_gate)
        else:
            vel_height_gate = 1.0
        spin_threshold = tracking.get("spin_yaw_threshold", 0.0)
        if spin_threshold > 0.0:
            yaw_scale = torch.where(
                yaw_target.abs() > spin_threshold,
                yaw_error.new_tensor(tracking["spin_yaw_error_scale"]),
                yaw_error.new_tensor(tracking["yaw_error_scale"]),
            )
        else:
            yaw_scale = tracking["yaw_error_scale"]
        if stairs_task is not None and stairs_task.active and stairs_task.allow_body_slide:
            sliding = stairs_task.is_step_up_sliding()
            if sliding.any():
                pitch_cost = torch.where(sliding, 0.10 * pitch_cost, pitch_cost)
        tracking_reward = (
            tracking["forward_reward_weight"]
            * forward_upright_gate
            * vel_height_gate
            * torch.exp(-forward_error.clamp(-forward_clip, forward_clip).square() / tracking["forward_error_width"])
            + flat_fast_reward
            - (tracking["forward_error_scale"] * forward_error).square()
            + tracking["yaw_reward_weight"]
            * vel_height_gate
            * torch.exp(-yaw_error.clamp(-yaw_clip, yaw_clip).square() / tracking["yaw_error_width"])
            - (yaw_scale * yaw_error).square()
            - tracking["standing_drift_weight"] * (stand * lin_vel[:, :2].abs().sum(dim=1))
            + tracking["pitch_reward_weight"] * torch.exp(-gx.square() / tracking["pitch_width"])
            + tracking["roll_reward_weight"] * torch.exp(-gy.square() / tracking["roll_width"])
            - (pitch_cost + roll_cost)
            + (1.0 if stairs_relax_height is None else (~stairs_relax_height).float())
            * tracking["height_reward_weight"]
            * torch.exp(-height_error.clamp(-height_clip, height_clip).square() / tracking["height_error_width"])
            - (~airborne if stairs_relax_height is None else (~airborne & ~stairs_relax_height))
            * (tracking["height_error_scale"] * height_error).square()
        )
        wheel_vel = joint_velocity[:, 4:]
        wheel_torque = torque[:, 4:]
        unloaded_wheel = wheel_force < regularization["unloaded_wheel_force_threshold"]
        forward_wheel_vel = wheel_vel * env.wheel_direction
        target_wheel_vel = forward_target[:, None] / env.wheel_radius
        unloaded_wheel_spin = (unloaded_wheel * (forward_wheel_vel - target_wheel_vel).square()).sum(dim=1)
        spin_weight = regularization["unloaded_wheel_spin_weight"]
        extra_spin_weight = regularization["bar_unloaded_wheel_spin_extra_weight"]
        if extra_spin_weight:
            spin_weight = spin_weight + extra_spin_weight * env.straight_bar_episode
        contact_weight = regularization["nonwheel_contact_weight"] + regularization["airborne_nonwheel_contact_extra_weight"] * in_air
        fall_weight = regularization["fall_weight"] + regularization["airborne_fall_extra_weight"] * in_air
        regularization_cost = (
            motion_cost
            + regularization["torque_weight"] * torque.square().sum(dim=1)
            + regularization["wheel_power_weight"] * (wheel_torque * wheel_vel).clamp_min(0.0).sum(dim=1)
            + spin_weight * unloaded_wheel_spin
            + (1.0 if stairs_relax_height is None else (~stairs_relax_height).float())
            * regularization["vertical_velocity_weight"] * lin_vel[:, 2].square()
            + (
                torch.where(sliding_mask, 0.35, 1.0)
                if (sliding_mask is not None and sliding_mask.any())
                else 1.0
            ) * regularization["body_angular_velocity_weight"] * ang_vel[:, :2].square().sum(dim=1)
            + contact_weight * bad_contact
            + fall_weight * fallen
        )
        reward = tracking_reward - regularization_cost
        if stairs_bonus is not None:
            reward = reward + stairs_bonus
        if tracking["flat_leg_drop_weight"]:
            flat_hold = (
                (env.surface == 0) & ~airborne & ~fallen & ~bad_contact
                & (env.height_rate.abs() <= 0.025)
                & ((env.goals[:, 2] - env.commands[:, 2]).abs() <= 0.01)
            )
            grounded_wheels = contact[:, env.wheel_links, 2] > regularization["unloaded_wheel_force_threshold"]
            leg_drop = (env.commands[:, 2:3] - env.measured_heights - 0.004).clamp_min(0.0)
            worst_drop = (leg_drop * grounded_wheels).max(dim=1).values
            drop_cost = smooth_l1_loss(
                worst_drop / tracking["flat_leg_drop_scale"], torch.zeros_like(worst_drop), reduction="none",
            )
            reward -= tracking["flat_leg_drop_weight"] * flat_hold * drop_cost
        impact = getattr(env, "leg_roll_impact", None)
        if impact is not None and env.auto_commands:
            grounded = contact[:, env.wheel_links, 2] > regularization["unloaded_wheel_force_threshold"]
            reward -= impact.cost(env, ang_vel, gravity, grounded, torque[:, :4], joint_velocity[:, :4])
        if tracking["flat_precision_yaw_weight"]:
            settled = (env.goals[:, 1] - yaw).abs() <= 0.12
            turning = precision_turn(env.commands) & (env.surface == 0) & settled & ~airborne & ~bad_contact & ~fallen
            if impact is not None:
                turning &= impact.recovery == 0
            turn_error = smooth_l1_loss(yaw_error / 0.20, torch.zeros_like(yaw_error), reduction="none")
            reward -= tracking["flat_precision_yaw_weight"] * turning * turn_error
        if self.flat_start_stop_cost is not None:
            goal_forward, goal_yaw = env.goals[:, :2].unbind(dim=1)
            parked_request = (
                stand & (goal_forward.abs() <= tracking["forward_deadband"])
                & (goal_yaw.abs() <= tracking["yaw_deadband"])
            )
            sampler = getattr(env, "special_command_sampler", None)
            launch_request = goal_forward.abs() > tracking["forward_deadband"]
            if sampler is None:
                launch_request.fill_(False)
            else:
                launch_request &= sampler.start_stop_env
            flat = (env.surface == 0) & ~fallen & ~bad_contact
            grounded = flat & ~airborne & (
                contact[:, env.wheel_links, 2] > regularization["unloaded_wheel_force_threshold"]
            ).all(dim=1)
            reward -= self.flat_start_stop_cost(
                env.robot.get_pos()[:, :2], env._yaw_from_quat(quat), goal_forward, measured_forward, ang_vel[:, 1],
                parked_request & flat, launch_request & flat, grounded,
            )
            calm_weight = park.get("park_calm_bonus_weight", 0.0)
            if calm_weight and fixed_height_gate is not None:
                pos_gate = torch.exp(-(self.flat_start_stop_cost.last_travel / park["park_position_scale"]).square())
                transmission = getattr(env, "wheel_transmission", None)
                if transmission is not None:
                    wheel_speed_abs = transmission.velocity.abs().mean(dim=1) * env.wheel_radius
                else:
                    wheel_speed_abs = wheel_vel.abs().mean(dim=1) * env.wheel_radius
                calm_pitch = torch.exp(-(ang_vel[:, 1] / park["park_calm_pitch_scale"]).square())
                calm_band = torch.exp(-(self.park_pitch_band_cost.last_filtered / park["park_calm_band_scale"]).square())
                calm_wheel = torch.exp(-(wheel_speed_abs / park["park_calm_wheel_scale"]).square())
                reward += calm_weight * fixed_height_gate * pos_gate * (
                    0.40 * calm_pitch + 0.35 * calm_band + 0.25 * calm_wheel
                )
        if self.braking_cost is not None:
            braking_cfg = self.settings["braking"]
            on_transition = (env.surface != 0) & getattr(env, "transition_course", False)
            on_brake_surface = (
                torch.ones_like(fallen)
                if braking_cfg.get("terrain_surfaces", False)
                else (env.surface == 0) | on_transition
            )
            grounded_brake = ~airborne
            if braking_cfg.get("recontact_trigger", False):
                wheels_loaded = (wheel_force >= regularization["unloaded_wheel_force_threshold"]).any(dim=1)
                grounded_brake = grounded_brake & wheels_loaded
            eligible = on_brake_surface & grounded_brake & ~fallen
            suspended = None
            if braking_cfg["preserve_across_airborne"] or braking_cfg.get("recontact_trigger", False):
                suspended = on_brake_surface & ~grounded_brake & ~fallen
            reward -= self.braking_cost(forward, env.goals[:, 0], measured_forward, gx, ang_vel[:, 1], eligible,
                                        suspended=suspended)
        if self.minimum_body_clearance is None:
            return reward
        offsets = wheels - env.robot.get_pos()[:, None]
        return reward + self._airborne_reward(
            airborne, wheel_time, offsets, quat, forward, lin_vel, wheel_vel, wheel_torque
        )
