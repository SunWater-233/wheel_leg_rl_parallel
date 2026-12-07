"""Fixed slope-to-rough transitions; score braking and optionally trace every control step."""

import argparse
import csv
from itertools import product
from math import ceil, cos, sin
from pathlib import Path

import genesis as gs
from genesis.utils.geom import transform_by_quat
import numpy as np
import torch

from configs.schema import TRAINING_DIR, load_config
from eval.harness import configure_eval_locomotion, load_eval_batch, load_eval_policies
from robots.v02.adapter import FRONT_PLATE_PROBES, REAR_PLATE_PROBES
from tasks.locomotion_env import WheelLegLocomotionEnv
from tasks.terrains import TransitionLanes


DROPS = (0.0, 0.060, 0.110, 0.185)
SKEWS = (0.0, 0.32)
BIDIR_SKEWS_RAD = (0.0, 0.25)
HEIGHTS = (0.20, 0.24)
APPROACH_S = 20.0
STOP_S = 4.5
HOLD_S = 0.24
EXTRA_STOP_M = 0.30
BIDIR_LANE_WIDTH = 4.5
BIDIR_DECK_HALF_L = 2.6
BIDIR_DECK_HALF_W = 2.0
BIDIR_SPAWN_X = 1.45
BIDIR_APPROACH_S = 10.0


class VerticalStepDownEnv(WheelLegLocomotionEnv):
    """Vertical-face box decks for bidirectional forward/reverse step-down braking evaluation."""

    def __init__(self, *args, drops=DROPS, **kwargs):
        self._drops = tuple(drops)
        super().__init__(*args, **kwargs)

    def _add_ground(self, material, viewer):
        self.lanes = None
        self.ground = None
        self.terrain_contacts = []
        super(WheelLegLocomotionEnv, self)._add_ground(material, viewer)
        self.terrain_contacts.append(self.plane_ground)
        self.drop_lane_centers = [(i + 0.5) * BIDIR_LANE_WIDTH for i in range(len(self._drops))]
        deck_surface = gs.surfaces.Default(color=(0.73, 0.47, 0.27), roughness=0.95) if viewer else None
        for cy, drop in zip(self.drop_lane_centers, self._drops, strict=True):
            if drop <= 0.0:
                continue
            box = gs.morphs.Box(
                pos=(0.0, cy, 0.5 * drop),
                size=(2.0 * BIDIR_DECK_HALF_L, 2.0 * BIDIR_DECK_HALF_W, drop),
                fixed=True,
                visualization=viewer,
            )
            self.terrain_contacts.append(self.scene.add_entity(box, material=material, surface=deck_surface))

    def _initialize_task(self):
        super()._initialize_task()
        self.env_drop_height = self.commands.new_zeros(self.num_envs)
        self.env_lane_y = self.commands.new_zeros(self.num_envs)
        self._front_probes = self.commands.new_tensor(FRONT_PLATE_PROBES)
        self._rear_probes = self.commands.new_tensor(REAR_PLATE_PROBES)

    def ground_height_at(self, pos):
        points = pos.reshape(self.num_envs, -1, 3)
        on_deck = (
            (points[..., 0].abs() <= BIDIR_DECK_HALF_L)
            & ((points[..., 1] - self.env_lane_y[:, None]).abs() <= BIDIR_DECK_HALF_W)
        )
        z = self.env_drop_height[:, None] * on_deck
        return z.reshape(pos.shape[:-1])

    def _plate_clearance(self, base_pos, base_quat):
        probes = torch.cat((self._front_probes, self._rear_probes), dim=0)
        p_local = probes[None, :, :].expand(self.num_envs, -1, -1).contiguous()
        q_exp = base_quat[:, None, :].expand(-1, probes.shape[0], -1).contiguous()
        p_world = transform_by_quat(p_local, q_exp) + base_pos[:, None, :]
        ground = self.ground_height_at(p_world)
        clearance = p_world[..., 2] - ground
        front_clear = clearance[:, :len(FRONT_PLATE_PROBES)].amin(dim=1)
        rear_clear = clearance[:, len(FRONT_PLATE_PROBES):].amin(dim=1)
        return front_clear, rear_clear

    def _after_step(self, extras, done, lin_vel, ang_vel):
        super()._after_step(extras, done, lin_vel, ang_vel)
        contact = self.robot.get_links_net_contact_force()
        base_pos = self.robot.get_pos().clone()
        base_quat = self.robot.get_quat().contiguous()
        front_clear, rear_clear = self._plate_clearance(base_pos, base_quat)
        extras["bd_pos"] = base_pos
        extras["bd_vel"] = lin_vel.clone()
        extras["bd_wheels"] = torch.stack([w.get_anchor_pos() for w in self.wheels], dim=1)
        extras["bd_wheel_load"] = contact[:, self.wheel_links, 2].clone()
        extras["bd_front_clear"] = front_clear
        extras["bd_rear_clear"] = rear_clear
        extras["bd_guide_force"] = (
            contact[:, self.guide_links].norm(dim=-1).amax(dim=1)
            if self.guide_links else base_pos.new_zeros(self.num_envs)
        )
        if self.plate_links:
            extras["bd_front_plate_force"] = contact[:, self.front_plate_link].norm(dim=-1)
            extras["bd_rear_plate_force"] = contact[:, self.rear_plate_link].norm(dim=-1)
            extras["bd_plate_force"] = contact[:, self.plate_links].norm(dim=-1).amax(dim=1)
        else:
            body_f = contact[:, self.body_links].norm(dim=-1).amax(dim=1)
            extras["bd_front_plate_force"] = body_f
            extras["bd_rear_plate_force"] = body_f
            extras["bd_plate_force"] = body_f
        extras["bd_body_force"] = contact[:, self.body_links].norm(dim=-1).amax(dim=1)
        extras["bd_airborne"] = self.scut_reward.air_time > 0


def _setup_bidirectional(env, cases, n_models):
    env.auto_commands = False
    n = len(cases)
    qpos = env.home_qpos.clone()
    lane_y = env.commands.new_zeros(n * n_models)
    drop_h = env.commands.new_zeros(n * n_models)
    heights = env.commands.new_zeros(n * n_models)
    for j in range(n_models):
        for i, (drop_idx, direction, skew_rad, _spd, rob_h, _rel_mode) in enumerate(cases):
            idx = j * n + i
            cy = env.drop_lane_centers[drop_idx]
            dh = env._drops[drop_idx]
            lane_y[idx] = cy
            drop_h[idx] = dh
            heights[idx] = rob_h
            # Forward (+1) starts on +X side moving toward +BIDIR_DECK_HALF_L; reverse (-1) starts on -X side moving toward -BIDIR_DECK_HALF_L.
            qpos[idx, env.base_xy[0]] = direction * BIDIR_SPAWN_X
            qpos[idx, env.base_xy[1]] = cy
            qpos[idx, env.base_quat[0]] = cos(0.5 * skew_rad)
            qpos[idx, env.base_quat[1]] = 0.0
            qpos[idx, env.base_quat[2]] = 0.0
            qpos[idx, env.base_quat[3]] = sin(0.5 * skew_rad)
    env.env_lane_y.copy_(lane_y)
    env.env_drop_height.copy_(drop_h)
    env.spawn_y.copy_(lane_y)
    env._reset_envs(env.all_envs)
    stance = env._poses(heights)
    qpos[:, env.pose_indices] = stance
    qpos[:, env.pose_indices[0]] += drop_h
    env.robot.set_qpos(qpos, envs_idx=env.all_envs, zero_velocity=True)
    env.commands[:, 2] = heights
    env.goals[:, 2] = heights
    env.measured_heights[:] = heights[:, None]
    if env.heading_hold_enabled:
        env.heading_target.copy_(env._yaw_from_quat(qpos[:, env.base_quat]))
        env.heading_turning.zero_()


@torch.inference_mode()
def drive_bidirectional(env, policies, cases):
    n = len(cases)
    n_models = len(policies)
    _setup_bidirectional(env, cases, n_models)

    direction = env.commands.new_tensor([d for _, d, _, _, _, _ in cases]).repeat(n_models)
    speed_mag = env.commands.new_tensor([s for _, _, _, s, _, _ in cases]).repeat(n_models)
    drop_h = env.env_drop_height.clone()
    rel_codes = env.all_envs.new_tensor(
        [{"edge": 0, "landing": 1, "keep": 2}[rm] for _, _, _, _, _, rm in cases]
    ).repeat(n_models)
    signed_speed = direction * speed_mag
    max_stop_distance = speed_mag.square() / (2.0 * env.manual_forward_acceleration) + (0.45 if env.manual_forward_acceleration >= 2.0 else EXTRA_STOP_M)

    total = len(direction)
    dt = env.control_dt
    active = torch.ones(total, dtype=torch.bool, device=env.device)
    crossed = torch.zeros_like(active)
    stopped = torch.zeros_like(active)
    fallen = torch.zeros_like(active)
    stop_requested = torch.zeros_like(active)
    was_airborne = torch.zeros_like(active)
    landed_lower = torch.zeros_like(active)

    request_t = torch.zeros(total, device=env.device)
    settled_t = torch.zeros(total, device=env.device)
    request_x = torch.zeros(total, device=env.device)
    excess_distance = torch.zeros(total, device=env.device)
    pitch_peak = torch.zeros(total, device=env.device)
    roll_peak = torch.zeros(total, device=env.device)
    post_contact_speed = torch.zeros(total, device=env.device)
    still = torch.zeros(total, dtype=torch.long, device=env.device)
    min_plate_clear = torch.full((total,), 1.0, device=env.device)
    max_plate_force = torch.zeros(total, device=env.device)
    plate_impulse = torch.zeros(total, device=env.device)
    max_guide_force = torch.zeros(total, device=env.device)
    first_guide_t = torch.full((total,), float("nan"), device=env.device)
    first_plate_t = torch.full((total,), float("nan"), device=env.device)
    first_lower_wheel_t = torch.full((total,), float("nan"), device=env.device)

    for step in range(ceil((BIDIR_APPROACH_S + STOP_S) / dt)):
        t = (step + 1) * dt
        goal = signed_speed.masked_fill(stop_requested | ~active, 0.0)
        env.goals[:, 0] = goal
        env.goals[:, 1] = 0.0
        lin_vel, ang_vel, _, _ = env._base_state()
        env._advance_commands(lin_vel, ang_vel, slew=True)
        target = env.commands[:, 0].clone()
        obs = env.get_observations()
        actions = torch.cat([policy(obs[j * n:(j + 1) * n]) for j, policy in enumerate(policies)])
        _, _, done, extra = env.step(actions)

        pos = extra["bd_pos"]
        vel = extra["bd_vel"]
        wheels = extra["bd_wheels"]
        wload = extra["bd_wheel_load"]
        pforce = extra["bd_plate_force"]
        gforce = extra["bd_guide_force"]
        pitch = extra["pitch_deg"].abs()
        roll = extra["posture"][:, 0]

        # Directional coordinate relative to step edge (+BIDIR_DECK_HALF_L for fwd, -BIDIR_DECK_HALF_L for rev)
        along_x = pos[:, 0] * direction
        along_edge = along_x - BIDIR_DECK_HALF_L
        wheel_along_edge = wheels[..., 0] * direction[:, None] - BIDIR_DECK_HALF_L
        wheel_bot_z = wheels[..., 2] - env.wheel_radius
        loaded = wload > 5.0

        # Trailing plate clearance is the critical edge-crossing clearance (rear for fwd, front for rev)
        trail_clear = torch.where(direction > 0, extra["bd_rear_clear"], extra["bd_front_clear"])
        near_edge = active & (wheel_along_edge.amax(dim=1) >= -0.35) & (along_edge <= 1.2)
        min_plate_clear = torch.where(near_edge, torch.minimum(min_plate_clear, trail_clear), min_plate_clear)
        max_plate_force = torch.maximum(max_plate_force, pforce.masked_fill(~active, 0.0))
        plate_impulse += (pforce * dt).masked_fill(~active, 0.0)
        max_guide_force = torch.maximum(max_guide_force, gforce.masked_fill(~active, 0.0))

        # Contact sequence timestamps once entering edge zone
        in_edge_zone = active & (wheel_along_edge.amax(dim=1) >= -0.25)
        guide_hit = in_edge_zone & (gforce > 5.0) & torch.isnan(first_guide_t)
        plate_hit = in_edge_zone & (pforce > 5.0) & torch.isnan(first_plate_t)
        on_lower = (wheel_along_edge >= 0.02) & (wheel_bot_z <= 0.025) & loaded
        wheel_hit = in_edge_zone & on_lower.any(dim=1) & torch.isnan(first_lower_wheel_t)
        first_guide_t = torch.where(guide_hit, torch.full_like(first_guide_t, t), first_guide_t)
        first_plate_t = torch.where(plate_hit, torch.full_like(first_plate_t, t), first_plate_t)
        first_lower_wheel_t = torch.where(wheel_hit, torch.full_like(first_lower_wheel_t, t), first_lower_wheel_t)

        crossed |= active & ~done & (wheel_along_edge >= 0.10).all(dim=1)
        was_airborne |= active & ~loaded.any(dim=1)
        landed_lower |= active & ((drop_h <= 0.0) & (wheel_along_edge.amax(dim=1) >= 0.05) | on_lower.any(dim=1))

        # Throttle release triggers by mode
        edge_release = (rel_codes == 0) & (wheel_along_edge.amax(dim=1) >= 0.05)
        land_release = (rel_codes == 1) & landed_lower
        release = active & ~done & ~stop_requested & (edge_release | land_release)
        request_t = torch.where(release, torch.full_like(request_t, t), request_t)
        request_x = torch.where(release, along_x, request_x)

        braking = active & stop_requested
        post_contact_speed = torch.maximum(
            post_contact_speed,
            (vel[:, 0] * direction).clamp_min(0.0).masked_fill(~(braking & landed_lower), 0.0),
        )
        excess_distance = torch.maximum(excess_distance, (along_x - request_x).clamp_min(0.0).masked_fill(~braking, 0.0))
        pitch_peak = torch.maximum(pitch_peak, pitch.masked_fill(~active, 0.0))
        roll_peak = torch.maximum(roll_peak, roll.masked_fill(~active, 0.0))

        stable = (
            braking & crossed & ~done & (target.abs() <= 0.025)
            & (vel[:, :2].norm(dim=1) <= 0.08) & (pitch <= 8.0) & (roll <= 8.0) & loaded.all(dim=1)
        )
        still = torch.where(stable, still + 1, 0)
        settled = still >= round(HOLD_S / dt)
        keep_done = (rel_codes == 2) & active & ~done & crossed & (along_edge >= 1.25) & loaded.all(dim=1)
        settled_t = torch.where(settled, t - request_t, settled_t)
        stopped |= settled | keep_done
        fallen |= active & extra["fallen"]
        stop_requested |= release
        expired = torch.where(stop_requested, t - request_t >= STOP_S, t >= BIDIR_APPROACH_S)
        active &= ~(done | expired | settled | keep_done)
        if not active.any().item():
            break

    passed = torch.where(
        rel_codes == 2,
        stopped & ~fallen,
        stopped & ~fallen & (excess_distance <= max_stop_distance),
    )
    return torch.column_stack((
        crossed.float(),
        stopped.float(),
        passed.float(),
        fallen.float(),
        settled_t,
        excess_distance,
        max_stop_distance,
        post_contact_speed,
        pitch_peak,
        roll_peak,
        min_plate_clear,
        max_plate_force,
        plate_impulse,
        max_guide_force,
        first_guide_t,
        first_plate_t,
        first_lower_wheel_t,
    )).tolist()


def _format_contact_order(t_guide, t_plate, t_wheel):
    events = []
    if np.isfinite(t_guide):
        events.append((t_guide, "guide"))
    if np.isfinite(t_plate):
        events.append((t_plate, "plate"))
    if np.isfinite(t_wheel):
        events.append((t_wheel, "wheel"))
    events.sort()
    return ">".join(name for _, name in events) if events else "none"


def compare_bidirectional(args):
    config = load_config(args.config)
    task = config["task"]
    task["domain_randomization"]["enabled"] = False
    task["use_cad_split_base"] = args.split_base
    if args.split_base:
        task["use_cad_base_hull"] = False
    task["termination"]["plate_fall_force_n"] = args.plate_fall_force
    loco = task["locomotion"]
    loco["terrain"] = "plane"
    loco["terrain_traversal"] = False
    loco["low_recovery"]["flat_episode_fraction"] = 0.0
    loco["stationary_episode_fraction"] = 0.0
    loco["events"]["enabled"] = False
    loco["manual_forward_acceleration"] = args.brake_accel
    if args.hw_timing:
        loco["leg_target_delay_steps"] = [9, 9]
        loco["wheel_target_delay_steps_range"] = [12, 12]
        loco["imu_obs_delay_steps"] = [3, 3]
        loco["leg_torque_lpf_tau_s"] = [0.008, 0.008]
        loco["leg_fb_delay_steps"] = [1, 1]
        loco["leg_vel_delay_steps"] = [3, 3]
        loco["wheel_backlash_deg"] = [0.8, 0.8]
        loco["wheel_armature"] = 0.005

    drops = tuple(float(v) for v in args.drops.split(",")) if args.drops else DROPS
    speeds = tuple(float(v) for v in args.speeds.split(",")) if args.speeds else (0.35, 0.55, 0.80, 1.20)
    heights = tuple(float(v) for v in args.heights.split(",")) if args.heights else HEIGHTS
    skews = tuple(float(v) for v in args.skews.split(",")) if args.skews else BIDIR_SKEWS_RAD
    rel_modes = tuple(v.strip() for v in args.release_modes.split(",") if v.strip())

    cases = []
    for rm in rel_modes:
        for d_idx, dh in enumerate(drops):
            if rm != "edge" and dh == 0.0:
                continue
            rm_skews = skews if rm == "edge" else (0.0,)
            for direction in (1.0, -1.0):
                for skew_rad in rm_skews:
                    for spd in speeds:
                        for rob_h in heights:
                            cases.append((d_idx, direction, skew_rad, spd, rob_h, rm))

    batch = load_eval_batch(args.checkpoints, require_same_model=True)
    configure_eval_locomotion(loco, batch)
    env = VerticalStepDownEnv(
        TRAINING_DIR / batch.first_run["model"],
        len(cases) * len(batch.paths),
        episode_seconds=BIDIR_APPROACH_S + STOP_S + 2.0,
        task_config=task,
        drops=drops,
    )
    policies = load_eval_policies(env, batch)
    raw = drive_bidirectional(env, policies, cases)

    rows = []
    for j, ckpt in enumerate(args.checkpoints):
        group = raw[j * len(cases):(j + 1) * len(cases)]
        fwd_pass, rev_pass, fwd_dist, rev_dist = [], [], [], []
        hard_hits = 0
        falls = 0
        for i, ((d_idx, direction, skew_rad, spd, rob_h, rm), vals) in enumerate(zip(cases, group, strict=True)):
            (cr, st, pa, fl, st_t, dist, lim, pcs, pp, pr, mpc, mpf, pimp, mgf, tg, tp, tw) = vals
            hard = (mpf > 20.0) or (pimp > 0.5)
            hard_hits += int(hard)
            falls += int(fl)
            if rm == "edge":
                if direction > 0:
                    fwd_pass.append(bool(pa))
                    fwd_dist.append(dist)
                else:
                    rev_pass.append(bool(pa))
                    rev_dist.append(dist)
            rows.append(dict(
                checkpoint=str(ckpt),
                case_index=i,
                geometry="split_cad" if args.split_base else "single_hull",
                release_mode=rm,
                drop_mm=round(drops[d_idx] * 1000.0, 1),
                direction="fwd" if direction > 0 else "rev",
                skew_rad=skew_rad,
                speed_m_s=spd,
                height_m=rob_h,
                crossed=bool(cr),
                stopped=bool(st),
                passed=bool(pa),
                fallen=bool(fl),
                hard_plate_hit=hard,
                stop_s=round(st_t, 3) if st else None,
                distance_m=round(dist, 4),
                distance_limit_m=round(lim, 4),
                peak_speed_after_touchdown_m_s=round(pcs, 4),
                peak_abs_pitch_deg=round(pp, 2),
                peak_abs_roll_deg=round(pr, 2),
                min_plate_clearance_mm=round(mpc * 1000.0, 2),
                max_plate_force_n=round(mpf, 2),
                plate_impulse_ns=round(pimp, 4),
                max_guide_force_n=round(mgf, 2),
                contact_order=_format_contact_order(tg, tp, tw),
            ))
        fp90 = float(np.percentile(fwd_dist, 90)) if fwd_dist else 0.0
        rp90 = float(np.percentile(rev_dist, 90)) if rev_dist else 0.0
        print(
            f"{ckpt.name} [{'split' if args.split_base else 'hull'}]: "
            f"fwd={sum(fwd_pass)}/{len(fwd_pass)} (P90={fp90:.3f}m), "
            f"rev={sum(rev_pass)}/{len(rev_pass)} (P90={rp90:.3f}m), "
            f"fell={falls}/{len(group)}, hard_plate={hard_hits}/{len(group)}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


class LandingLanes(TransitionLanes):
    variations = tuple(product(DROPS, SKEWS))

    def __init__(self, settings):
        super().__init__(settings)
        self.field.fill(0)
        self.spawn_z.fill(0)
        self.forward_only[self.variants:] = True
        rng = np.random.default_rng(settings['terrain_seed'])
        nx = self.field.shape[0]
        ny = round(self.lane_width / self.spacing)
        x = (np.arange(nx) * self.spacing - self.half_length)[:, None]
        y = (np.arange(ny) * self.spacing - self.lane_width / 2)[None, :]
        for lane, (drop, skew) in enumerate(self.variations, self.variants):
            along = x - skew * y
            rise = 0.10 * np.clip(along + 2.4, 0.0, 2.4)
            rough = rng.uniform(-0.008, 0.008, ((nx + 3) // 4, (ny + 3) // 4))
            rough = rough.repeat(4, axis=0).repeat(4, axis=1)[:nx, :ny]
            lower = 0.24 - drop + rough * np.clip(along / 0.30, 0.0, 1.0)
            tile = np.where(along < -1e-8, rise, lower)
            self.field[:, lane * ny:(lane + 1) * ny] = np.rint(tile / self.vertical_scale)
            self.reverse_spawn_z[lane] = self.field[-1, lane * ny + ny // 2] * self.vertical_scale
        self.field[:, -1] = self.field[:, -2]


class LandingEnv(WheelLegLocomotionEnv):
    def _make_lanes(self, settings):
        return LandingLanes(settings)

    def _termination(self, height, gravity, contact):
        fallen, outside = super()._termination(height, gravity, contact)
        self.transition_contacts_z = contact[:, self.wheel_links, 2]
        self.transition_outside = outside
        return fallen, outside

    def _after_step(self, extras, done, lin_vel, ang_vel):
        super()._after_step(extras, done, lin_vel, ang_vel)
        extras['landing_pos'] = self.robot.get_pos().clone()
        extras['landing_vel'] = lin_vel.clone()
        extras['landing_wheel_load'] = self.transition_contacts_z.clone()
        extras['landing_edge'] = torch.stack([wheel.get_anchor_pos()[:, :2] for wheel in self.wheels], dim=1)
        extras['landing_outside'] = self.transition_outside.clone()
        extras['landing_airborne'] = self.scut_reward.air_time > 0
        extras['landing_brake_active'] = self.scut_reward.braking_cost.direction != 0
        if self.collect_trace:
            extras['landing_wheel_torque'] = self.robot.get_dofs_control_force(self.wheel_dofs) * self.wheel_direction
            extras['landing_wheel_speed'] = self.robot.get_dofs_velocity(self.wheel_dofs) * self.wheel_direction
            extras['landing_pitch_rate'] = ang_vel[:, 1].clone()


def prepare(env, cases, model_count):
    env.auto_commands = False
    env.demo_surface = env.lanes.surfaces.index('transitions')
    env.demo_reverse = False
    n = len(cases)
    for variant, height in dict.fromkeys((v, h) for v, _, h in cases):
        env.demo_initial_height = height
        env.demo_variant = variant
        ids = env.surface.new_tensor([j * n + i for j in range(model_count)
                                       for i, (v, _, h) in enumerate(cases) if (v, h) == (variant, height)])
        env._reset_envs(ids)


@torch.inference_mode()
def drive(env, policies, cases, trace):
    prepare(env, cases, len(policies))
    env.collect_trace = trace is not None
    speed = env.commands.new_tensor([s for _, s, _ in cases]).repeat(len(policies))
    skew = env.commands.new_tensor([LandingLanes.variations[v][1] for v, _, _ in cases]).repeat(len(policies))
    max_stop_distance = speed.square() / (2 * env.manual_forward_acceleration) + EXTRA_STOP_M
    center_y = env.spawn_y.clone()
    active = torch.ones_like(speed, dtype=torch.bool)
    crossed = torch.zeros_like(active)
    stopped = torch.zeros_like(active)
    fallen = torch.zeros_like(active)
    outside = torch.zeros_like(active)
    airborne_during_stop = torch.zeros_like(active)
    brake_while_airborne = torch.zeros_like(active)
    was_airborne = torch.zeros_like(active)
    touched = torch.zeros_like(active)
    stop_requested = torch.zeros_like(active)
    request_t = torch.zeros_like(speed)
    settled_t = torch.zeros_like(speed)
    request_x = torch.zeros_like(speed)
    excess_distance = torch.zeros_like(speed)
    pitch_peak = torch.zeros_like(speed)
    roll_peak = torch.zeros_like(speed)
    post_contact_speed = torch.zeros_like(speed)
    still = torch.zeros_like(speed, dtype=torch.long)
    elapsed = torch.zeros_like(speed)
    n = len(cases)
    dt = env.control_dt
    for i in range(ceil((APPROACH_S + STOP_S) / dt)):
        t = (i + 1) * dt
        goal = speed.masked_fill(stop_requested | ~active, 0.0)
        env.goals[:, 0] = goal
        vx, ang, _, _ = env._base_state()
        env._advance_commands(vx, ang)
        target = env.commands[:, 0].clone()
        obs = env.get_observations()
        actions = torch.cat([policy(obs[j * n:(j + 1) * n]) for j, policy in enumerate(policies)])
        _, _, done, extra = env.step(actions)
        pos, vel, wheels = (extra[k] for k in ('landing_pos', 'landing_vel', 'landing_edge'))
        x, y, z = pos.unbind(1)
        wheel_x = wheels[..., 0] - skew[:, None] * (wheels[..., 1] - center_y[:, None])
        crossed |= active & ~done & (wheel_x >= 0.10).all(1)
        # Release the throttle as the leading wheel rolls past the edge, whether or not
        # the trailing wheel has landed. The scored request starts at the next control tick.
        release = active & ~done & ~stop_requested & (wheel_x.amax(1) >= 0.05)
        request_t.masked_fill_(release, t)
        request_x = torch.where(release, x, request_x)
        braking = active & stop_requested
        loaded = extra['landing_wheel_load'] > 5.0
        pitch, roll = extra['pitch_deg'], extra['posture'][:, 0]
        airborne = extra['landing_airborne']
        airborne_during_stop |= braking & airborne
        brake_while_airborne |= braking & airborne & extra['landing_brake_active']
        was_airborne |= active & ~loaded.any(1)
        touched |= active & was_airborne & loaded.any(1)
        post_contact_speed = torch.maximum(post_contact_speed, vel[:, 0].abs().masked_fill(~(braking & touched), 0))
        excess_distance = torch.maximum(excess_distance, (x - request_x).masked_fill(~braking, 0))
        pitch_peak = torch.maximum(pitch_peak, pitch.abs().masked_fill(~active, 0))
        roll_peak = torch.maximum(roll_peak, roll.masked_fill(~active, 0))
        stable = (braking & crossed & ~done & (target.abs() <= 0.025) & (vel[:, :2].norm(dim=1) <= 0.08)
                  & (pitch.abs() <= 8.0) & (roll <= 8.0) & loaded.all(1))
        still = torch.where(stable, still + 1, 0)
        settled = still >= round(HOLD_S / dt)
        settled_t = torch.where(settled, t - request_t, settled_t)
        stopped |= settled
        fallen |= active & extra['fallen']
        outside |= active & extra['landing_outside']
        stop_requested |= release
        expired = torch.where(stop_requested, t - request_t >= STOP_S, t >= APPROACH_S)
        elapsed.masked_fill_(active, t)
        if trace is not None:
            record = active & ((wheel_x.amax(1) >= -0.55) | done)
            values = torch.column_stack((goal, target, pos, vel, pitch, roll, extra['landing_pitch_rate'],
                                          actions, extra['landing_wheel_speed'], extra['landing_wheel_torque'],
                                          extra['landing_wheel_load'], airborne, extra['landing_brake_active'],
                                          extra['fallen'], extra['landing_outside'], done))
            for j, values_row in zip(record.nonzero().flatten().tolist(), values[record].tolist(), strict=True):
                trace.writerow((j // n, j % n, round(t, 3), *(round(v, 6) for v in values_row)))
        active &= ~(done | expired | settled)
        if not active.any().item():
            break
    passed = stopped & (excess_distance <= max_stop_distance)
    return torch.column_stack((crossed, stopped, passed, fallen, outside, airborne_during_stop, brake_while_airborne,
                               elapsed, settled_t, excess_distance, max_stop_distance, post_contact_speed,
                               pitch_peak, roll_peak)).tolist()


def compare(args):
    config = load_config(args.config)
    task = config['task']
    settings = task['locomotion']
    if settings['terrain'] != 'transitions' or not task['scut_rough_reward']['braking']['enabled']:
        raise ValueError('The fixed landing test requires transitions and enabled braking')
    settings['terrain_seed'] = args.seed
    settings['low_recovery']['flat_episode_fraction'] = 0.0
    cases = list(product(range(len(LandingLanes.variations)), settings['transition_speed_levels'], HEIGHTS))
    if not cases:
        raise ValueError('Set transition_speed_levels in the test configuration')
    batch = load_eval_batch(args.checkpoints, require_same_model=True)
    speed_inputs = batch.speed_inputs
    configure_eval_locomotion(settings, batch)
    run = batch.first_run
    masked_count = sum(speed_inputs) if args.mask_actor_speed else 0
    env = LandingEnv(TRAINING_DIR / run['model'], len(cases) * (len(batch.paths) + masked_count),
                     episode_seconds=APPROACH_S + STOP_S + 1, task_config=task)
    policies = load_eval_policies(env, batch)
    labels = ['as_trained'] * len(policies)
    checkpoints = list(args.checkpoints)
    if args.mask_actor_speed:
        for path, policy, use_speed in zip(args.checkpoints, policies[:], speed_inputs, strict=True):
            if use_speed:
                def masked(obs, policy=policy):
                    obs = obs.copy()
                    obs['body_forward_speed'] = torch.zeros_like(obs['body_forward_speed'])
                    return policy(obs)
                policies.append(masked)
                checkpoints.append(path)
                labels.append('zero_speed_input')
    if args.trace:
        with args.trace.open('x', encoding='utf-8', newline='') as stream:
            trace = csv.writer(stream)
            trace.writerow('model_index case_index t_s goal_m_s target_m_s x_m y_m z_m vx_m_s vy_m_s vz_m_s '
                           'pitch_deg roll_deg pitch_rate_rad_s hip_l hip_r knee_l knee_r wheel_l wheel_r '
                           'wheel_l_rad_s wheel_r_rad_s wheel_l_nm wheel_r_nm wheel_l_load_n wheel_r_load_n '
                           'airborne brake_active fall outside reset'.split())
            raw = drive(env, policies, cases, trace)
    else:
        raw = drive(env, policies, cases, None)
    rows = []
    for j, (checkpoint, label) in enumerate(zip(checkpoints, labels, strict=True)):
        group = raw[j * len(cases):(j + 1) * len(cases)]
        for i, ((variant, speed, height), values) in enumerate(zip(cases, group, strict=True)):
            drop, skew = LandingLanes.variations[variant]
            crossed, stopped, passed, fallen, outside, airborne, brake_air, elapsed, stop, distance, limit, peak, pitch, roll = values
            rows.append(dict(checkpoint=str(checkpoint), input_mode=label, model_index=j, case_index=i, drop_cm=100 * drop,
                             skew=skew, speed_m_s=speed, height_m=height, crossed=bool(crossed), stopped=bool(stopped),
                             passed=bool(passed), fallen=bool(fallen), outside=bool(outside),
                             airborne_during_stop=bool(airborne), brake_while_airborne=bool(brake_air), elapsed_s=elapsed,
                             stop_s=stop if stopped else None, distance_m=distance, distance_limit_m=limit,
                             peak_speed_after_touchdown_m_s=peak, peak_abs_pitch_deg=pitch, peak_abs_roll_deg=roll))
        print(f'{checkpoint} [{label}]: {sum(row[0] for row in group):g} crossed, {sum(row[1] for row in group):g} stopped, '
              f'{sum(row[2] for row in group):g}/{len(group)} passed the distance gate', flush=True)
    with args.output.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', type=Path, nargs='+')
    parser.add_argument('--config', type=Path, default=TRAINING_DIR / "eval/profiles/landing_brake.toml")
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trace', type=Path)
    parser.add_argument('--mask-actor-speed', action='store_true',
                        help='Also score each speed-input policy with that input held at zero')
    parser.add_argument('--seed', type=int, default=541)
    parser.add_argument('--bidirectional', action='store_true',
                        help='Run vertical-face bidirectional forward/reverse step-down benchmark')
    parser.add_argument('--split-base', action='store_true',
                        help='Use split CAD front/rear plate colliders in bidirectional mode')
    parser.add_argument('--hw-timing', action='store_true',
                        help='Apply hardware-matched LPF8 + delay + backlash in bidirectional mode')
    parser.add_argument('--drops', type=str, default='0.0,0.10,0.20,0.30')
    parser.add_argument('--speeds', type=str, default='0.35,0.55,0.80,1.20')
    parser.add_argument('--heights', type=str, default='0.20,0.24')
    parser.add_argument('--skews', type=str, default='0.0,0.25')
    parser.add_argument('--release-modes', type=str, default='edge,landing,keep')
    parser.add_argument('--brake-accel', type=float, default=4.0)
    parser.add_argument('--plate-fall-force', type=float, default=0.0)
    args = parser.parse_args()
    gs.init(backend=gs.cuda, seed=123, logging_level='warning')
    try:
        if args.bidirectional:
            compare_bidirectional(args)
        else:
            compare(args)
    finally:
        gs.destroy()


if __name__ == '__main__':
    main()
