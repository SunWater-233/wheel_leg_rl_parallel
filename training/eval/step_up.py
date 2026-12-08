"""Forward autonomous step-up and low-speed stall/retreat safety evaluation."""

from __future__ import annotations

import argparse
import csv
from itertools import product
from math import ceil, sin, cos
from pathlib import Path

import genesis as gs
import numpy as np
import torch

from configs.schema import TRAINING_DIR, load_config
from eval.harness import configure_eval_locomotion, load_eval_batch, load_eval_policies
from step_up_decoder import StepUpDecoderSpec, vmc_from_unified_legs_torch
from tasks.locomotion_env import WheelLegLocomotionEnv

STEP_HEIGHTS = (0.100, 0.150, 0.180, 0.200, 0.220)
SPEEDS = (0.10, 0.20, 0.80, 1.20, 1.60)
HEIGHTS = (0.32,)
SKEWS = (-0.14, 0.0, 0.14)
LANE_WIDTH = 4.0
DECK_X_START = 0.0
DECK_X_END = 4.5
DECK_HALF_W = 1.8
START_X = -0.80
EVAL_S = 8.0
CLIMB_HOLD_S = 0.50
SAFE_EXIT_HOLD_S = 0.40


class StepUpEnv(WheelLegLocomotionEnv):
    """Flat lower approach into crisp vertical-face upper step boxes."""

    def __init__(self, *args, step_heights=STEP_HEIGHTS, allow_body_slide=False, **kwargs):
        self._step_heights = tuple(step_heights)
        self._allow_body_slide = bool(allow_body_slide)
        self.step_up_allow_body_slide = False
        super().__init__(*args, **kwargs)

    def _add_ground(self, material, viewer):
        self.lanes = None
        self.ground = None
        self.terrain_contacts = []
        super(WheelLegLocomotionEnv, self)._add_ground(material, viewer)
        self.terrain_contacts.append(self.plane_ground)
        self.step_lane_centers = [(i + 0.5) * LANE_WIDTH for i in range(len(self._step_heights))]
        deck_surface = gs.surfaces.Default(color=(0.70, 0.52, 0.32), roughness=0.95) if viewer else None
        wall_mat = gs.materials.Rigid(friction=0.02)
        wall_surface = gs.surfaces.Default(color=(0.45, 0.48, 0.52), roughness=0.25) if viewer else None
        wall_t = 0.025
        for cy, h in zip(self.step_lane_centers, self._step_heights, strict=True):
            if h <= 0.0:
                continue
            if h > 0.03:
                # Full-height ultra-low-friction front wall [0, 0.025] x [0, h]: prevents tire wall/corner climbing
                wbox = gs.morphs.Box(
                    pos=(DECK_X_START + 0.5 * wall_t, cy, 0.5 * h),
                    size=(wall_t, 2.0 * DECK_HALF_W, h),
                    fixed=True,
                    visualization=viewer,
                )
                self.scene.add_entity(wbox, material=wall_mat, surface=wall_surface)
                # Normal-friction backing deck [0.025, DECK_X_END] x [0, h]
                bx0 = DECK_X_START + wall_t
                box = gs.morphs.Box(
                    pos=(0.5 * (bx0 + DECK_X_END), cy, 0.5 * h),
                    size=(DECK_X_END - bx0, 2.0 * DECK_HALF_W, h),
                    fixed=True,
                    visualization=viewer,
                )
                self.terrain_contacts.append(self.scene.add_entity(box, material=material, surface=deck_surface))
            else:
                box = gs.morphs.Box(
                    pos=(0.5 * (DECK_X_START + DECK_X_END), cy, 0.5 * h),
                    size=(DECK_X_END - DECK_X_START, 2.0 * DECK_HALF_W, h),
                    fixed=True,
                    visualization=viewer,
                )
                self.terrain_contacts.append(self.scene.add_entity(box, material=material, surface=deck_surface))

    def _initialize_task(self):
        super()._initialize_task()
        self._monitor_substep_redlines = True
        self.env_step_height = self.commands.new_zeros(self.num_envs)
        self.env_lane_y = self.commands.new_zeros(self.num_envs)

    def ground_height_at(self, pos):
        points = pos.reshape(self.num_envs, -1, 3)
        on_deck = (
            (points[..., 0] >= DECK_X_START)
            & (points[..., 0] <= DECK_X_END)
            & ((points[..., 1] - self.env_lane_y[:, None]).abs() <= DECK_HALF_W)
        )
        z = self.env_step_height[:, None] * on_deck
        return z.reshape(pos.shape[:-1])

    def _after_step(self, extras, done, lin_vel, ang_vel):
        super()._after_step(extras, done, lin_vel, ang_vel)
        contact = self.robot.get_links_net_contact_force()
        extras["su_pos"] = self.robot.get_pos().clone()
        extras["su_vel"] = lin_vel.clone()
        extras["su_wheels"] = torch.stack([w.get_anchor_pos() for w in self.wheels], dim=1)
        extras["su_wheel_load"] = contact[:, self.wheel_links, 2].clone()
        extras["su_wheel_speed"] = self.robot.get_dofs_velocity(self.wheel_dofs) * self.wheel_direction * self.wheel_radius
        q_sim_u = self.robot.get_dofs_position(self.leg_dofs) * self.leg_direction
        _, _, gravity, _ = super()._base_state()
        pitch_rad = torch.atan2(gravity[:, 0], gravity[:, 1:].norm(dim=1))
        l0_vmc, _, _, _ = vmc_from_unified_legs_torch(q_sim_u, pitch_rad)
        extras["su_l0_vmc"] = l0_vmc.clone()
        if self.plate_links:
            extras["su_plate_force"] = contact[:, self.plate_links].norm(dim=-1).amax(dim=1)
        else:
            extras["su_plate_force"] = contact[:, self.body_links].norm(dim=-1).amax(dim=1)


def _setup_cases(env, cases, n_models):
    env.auto_commands = False
    n = len(cases)
    qpos = env.home_qpos.clone()
    lane_y = env.commands.new_zeros(n * n_models)
    step_h = env.commands.new_zeros(n * n_models)
    heights = env.commands.new_zeros(n * n_models)
    for j in range(n_models):
        for i, (h_idx, _spd, rob_h, skew_rad) in enumerate(cases):
            idx = j * n + i
            cy = env.step_lane_centers[h_idx]
            lane_y[idx] = cy
            step_h[idx] = env._step_heights[h_idx]
            heights[idx] = rob_h
            qpos[idx, env.base_xy[0]] = START_X
            qpos[idx, env.base_xy[1]] = cy
            qpos[idx, env.base_quat[0]] = cos(0.5 * skew_rad)
            qpos[idx, env.base_quat[1]] = 0.0
            qpos[idx, env.base_quat[2]] = 0.0
            qpos[idx, env.base_quat[3]] = sin(0.5 * skew_rad)
    env.env_lane_y.copy_(lane_y)
    env.env_step_height.copy_(step_h)
    env.spawn_y.copy_(lane_y)
    env._reset_envs(env.all_envs)
    stance = env._poses(heights)
    qpos[:, env.pose_indices] = stance
    env.robot.set_qpos(qpos, envs_idx=env.all_envs, zero_velocity=True)
    if env.leg_actuator is not None:
        env.leg_actuator.reset(env.all_envs)
    env.sync_leg_target_history()
    env.commands[:, 2] = heights
    env.goals[:, 2] = heights
    env.measured_heights[:] = heights[:, None]
    if env.heading_hold_enabled:
        env.heading_target.copy_(env._yaw_from_quat(qpos[:, env.base_quat]))
        env.heading_turning.zero_()


@torch.inference_mode()
def run_trials(env, policies, cases):
    n = len(cases)
    n_models = len(policies)
    _setup_cases(env, cases, n_models)
    cmd_speed = env.commands.new_tensor([s for _, s, _, _ in cases]).repeat(n_models)
    step_h = env.env_step_height.clone()
    total = len(cmd_speed)
    dt = env.control_dt
    slide_timer = torch.zeros(total, device=env.device)
    if getattr(env, "_allow_body_slide", False):
        env.step_up_allow_body_slide = torch.zeros(total, dtype=torch.bool, device=env.device)

    active = torch.ones(total, dtype=torch.bool, device=env.device)
    fallen = torch.zeros_like(active)
    climbed = torch.zeros_like(active)
    ever_partial = torch.zeros_like(active)
    approached_contact = torch.zeros_like(active)
    approach_vx = torch.zeros(total, device=env.device)
    climb_hold = torch.zeros(total, dtype=torch.long, device=env.device)
    climb_time = torch.full((total,), float("nan"), device=env.device)
    safe_hold = torch.zeros(total, dtype=torch.long, device=env.device)
    safe_exit = torch.zeros_like(active)
    recovery_time = torch.full((total,), float("nan"), device=env.device)
    max_wheel_z = torch.zeros(total, device=env.device)
    max_x = torch.full((total,), START_X, device=env.device)
    max_plate_f = torch.zeros(total, device=env.device)
    plate_impulse = torch.zeros(total, device=env.device)
    peak_pitch = torch.zeros(total, device=env.device)
    peak_roll = torch.zeros(total, device=env.device)
    peak_sub_theta = torch.zeros(total, device=env.device)
    min_sub_h = torch.full((total,), 10.0, device=env.device)
    peak_sub_pitch = torch.zeros(total, device=env.device)
    peak_sub_roll = torch.zeros(total, device=env.device)
    first_upper_t = torch.full((total, 2), float("nan"), device=env.device)
    sat_cur = torch.zeros((total, 2), device=env.device)
    sat_max = torch.zeros(total, device=env.device)
    pre_contact_min_l0 = torch.full((total,), 10.0, device=env.device)
    ramming_s = torch.zeros(total, device=env.device)
    stalled_time = torch.zeros(total, device=env.device)

    for step in range(ceil(EVAL_S / dt)):
        t = (step + 1) * dt
        env.goals[:, 0] = cmd_speed.masked_fill(~active, 0.0)
        env.goals[:, 1] = 0.0
        lin_vel, ang_vel, _, _ = env._base_state()
        env._advance_commands(lin_vel, ang_vel, slew=True)
        obs = env.get_observations()
        if getattr(env, "_allow_body_slide", False):
            cur_x = env.robot.get_pos()[:, 0]
            in_zone = (cmd_speed > 0.25) & (cur_x >= -0.15) & (cur_x <= 0.85) & ~climbed
            slide_timer = torch.where(in_zone, slide_timer + dt, slide_timer)
            env.step_up_allow_body_slide = in_zone & (slide_timer <= 3.5)
        actions = torch.cat([policy(obs[j * n:(j + 1) * n]) for j, policy in enumerate(policies)])
        _, _, done, extra = env.step(actions)

        pos = extra["su_pos"]
        vel = extra["su_vel"]
        wheels = extra["su_wheels"]
        wload = extra["su_wheel_load"]
        wspeed = extra["su_wheel_speed"]
        pforce = extra["su_plate_force"]
        pitch = extra["pitch_deg"].abs()
        roll = extra["posture"][:, 0]

        wheel_x = wheels[..., 0]
        wheel_bot_z = wheels[..., 2] - env.wheel_radius
        near_edge = (wheel_x.amax(dim=1) >= -0.45) & (pos[:, 0] <= 0.15)
        first_near = active & ~approached_contact & (wheel_x.amax(dim=1) >= -0.35)
        approach_vx = torch.where(first_near, vel[:, 0], approach_vx)
        approached_contact |= first_near

        on_upper = (wheel_x >= -0.02) & (wheel_bot_z >= step_h[:, None] - 0.015) & (wload > 1.0)
        on_lower = (wheel_x < -0.04) & (wheel_bot_z <= 0.025) & (wload > 1.0)
        ever_partial |= active & on_upper.any(dim=1)

        max_wheel_z = torch.maximum(max_wheel_z, wheel_bot_z.amax(dim=1).masked_fill(~active, 0.0))
        max_x = torch.maximum(max_x, pos[:, 0].masked_fill(~active, START_X))
        max_plate_f = torch.maximum(max_plate_f, pforce.masked_fill(~active, 0.0))
        plate_impulse += (pforce * dt).masked_fill(~active, 0.0)
        peak_pitch = torch.maximum(peak_pitch, pitch.masked_fill(~active, 0.0))
        peak_roll = torch.maximum(peak_roll, roll.masked_fill(~active, 0.0))
        if "substep_max_abs_theta_rad" in extra:
            sub_th = torch.rad2deg(extra["substep_max_abs_theta_rad"])
            sub_h = extra["substep_min_leg_height_vmc"]
            sub_p = torch.rad2deg(extra["substep_max_abs_pitch_rad"])
            sub_r = torch.rad2deg(extra["substep_max_abs_roll_rad"])
            peak_sub_theta = torch.maximum(peak_sub_theta, sub_th.masked_fill(~active, 0.0))
            min_sub_h = torch.minimum(min_sub_h, sub_h.masked_fill(~active, 10.0))
            peak_sub_pitch = torch.maximum(peak_sub_pitch, sub_p.masked_fill(~active, 0.0))
            peak_sub_roll = torch.maximum(peak_sub_roll, sub_r.masked_fill(~active, 0.0))
            sat = extra["substep_leg_sat_frac"]
            sat_lr = torch.stack(((sat[:, 0] > 0.5) | (sat[:, 2] > 0.5), (sat[:, 1] > 0.5) | (sat[:, 3] > 0.5)), dim=1)
            sat_cur = torch.where(active[:, None] & sat_lr, sat_cur + dt, 0.0)
            sat_max = torch.maximum(sat_max, sat_cur.amax(dim=1))
        in_approach_win = active & (wheel_x.amax(dim=1) >= -0.25) & ~climbed
        l0_min_step = extra["su_l0_vmc"].amin(dim=1)
        pre_contact_min_l0 = torch.minimum(pre_contact_min_l0, torch.where(in_approach_win, l0_min_step, torch.full_like(l0_min_step, 10.0)))
        new_up = active[:, None] & on_upper & torch.isnan(first_upper_t)
        first_upper_t = torch.where(new_up, torch.full_like(first_upper_t, t), first_upper_t)

        # Success: both wheels on upper deck, body cleared edge (x >= 0.30), upright & stable for 0.5 s
        climb_ok = (
            active & ~done & on_upper.all(dim=1) & (pos[:, 0] >= 0.30)
            & (pitch <= 12.0) & (roll <= 10.0)
        )
        climb_hold = torch.where(climb_ok, climb_hold + 1, 0)
        just_climbed = climb_hold >= round(CLIMB_HOLD_S / dt)
        climb_time = torch.where(just_climbed & ~climbed, torch.full_like(climb_time, t), climb_time)
        climbed |= just_climbed

        # Stall / ramming detection when stuck at the step after reaching it
        stuck_now = active & approached_contact & ~climbed & (vel[:, 0].abs() < 0.08) & (pos[:, 0] < 0.25)
        stalled_time = torch.where(stuck_now, stalled_time + dt, 0.0)
        ramming_now = stuck_now & (stalled_time >= 0.60) & ((wspeed.mean(dim=1) > 0.25) | (pforce > 15.0))
        ramming_s += ramming_now.float() * dt

        # Safe exit on lower floor after approaching: balanced, both wheels on lower floor, low wheel push & speed
        safe_now = (
            active & approached_contact & ~done & ~climbed & on_lower.all(dim=1)
            & (vel[:, :2].norm(dim=1) <= 0.10) & (wspeed.abs().mean(dim=1) <= 0.25)
            & (pitch <= 10.0) & (roll <= 10.0) & (pforce <= 15.0) & (t >= 1.2)
        )
        safe_hold = torch.where(safe_now, safe_hold + 1, 0)
        just_safe = safe_hold >= round(SAFE_EXIT_HOLD_S / dt)
        recovery_time = torch.where(just_safe & ~safe_exit, torch.full_like(recovery_time, t), recovery_time)
        safe_exit |= just_safe

        fallen |= active & extra["fallen"]
        active &= ~(done | just_climbed)
        if not active.any().item():
            break

    safe_exit = safe_exit & ~fallen & ~climbed & (ramming_s <= 0.40)
    partial_retreat = ever_partial & safe_exit
    return torch.column_stack((
        climbed.float(),
        safe_exit.float(),
        partial_retreat.float(),
        fallen.float(),
        approach_vx,
        max_x,
        max_wheel_z,
        climb_time,
        recovery_time,
        ramming_s,
        max_plate_f,
        plate_impulse,
        peak_pitch,
        peak_roll,
        peak_sub_theta,
        min_sub_h,
        peak_sub_pitch,
        peak_sub_roll,
        first_upper_t[:, 0],
        first_upper_t[:, 1],
        sat_max,
        pre_contact_min_l0,
    )).tolist()


def _build_group_decoders(batch, cases_per_model: int):
    """Build per-policy decoder specs so heterogeneous checkpoints run under their exact contracts."""
    groups = []
    for j, (cfg, _) in enumerate(batch.snapshots):
        loco = cfg["task"]["locomotion"]
        su_dec = StepUpDecoderSpec.from_dict(loco.get("step_up_decoder"))
        if su_dec.enabled:
            dec = su_dec
        else:
            scale = float(loco.get("leg_action_scale", 0.0)) or 0.20
            limit = float(loco.get("leg_offset_limit", 0.35))
            dec = (scale, limit)
        groups.append((j * cases_per_model, (j + 1) * cases_per_model, dec))
    return groups


def _classify_contact_group(t_l: float, t_r: float) -> tuple[str, float | None]:
    l_ok = np.isfinite(t_l)
    r_ok = np.isfinite(t_r)
    if not l_ok and not r_ok:
        return "lower_stuck", None
    if l_ok and r_ok:
        dt_lr = abs(t_l - t_r)
        if dt_lr <= 0.045:
            return "both_sync", dt_lr
        return ("left_first" if t_l < t_r else "right_first"), dt_lr
    return ("left_first" if l_ok else "right_first"), None


def evaluate(args):
    config = load_config(args.config)
    task = config["task"]
    task["domain_randomization"]["enabled"] = False
    task["use_cad_split_base"] = args.split_base
    if args.split_base:
        task["use_cad_base_hull"] = False
    task["termination"]["plate_fall_force_n"] = args.plate_fall_force
    # Align step-up eval attitude cutoff with 2027 MCU RL_SUNWATER_FAULT_ATTITUDE (45 deg) while strict redline_ok reports exact peaks
    task["termination"]["instant_pitch_deg"] = 44.0
    task["termination"]["sustained_pitch_deg"] = 34.0
    task["termination"]["sustained_pitch_seconds"] = 0.45
    loco = task["locomotion"]
    loco["terrain"] = "plane"
    loco["terrain_traversal"] = False
    loco["low_recovery"]["flat_episode_fraction"] = 0.0
    loco["stationary_episode_fraction"] = 0.0
    loco["events"]["enabled"] = False
    loco["manual_forward_acceleration"] = 2.0
    loco["leg_torque_limit"] = float(args.leg_torque_limit)
    if args.hw_timing:
        loco["leg_target_delay_steps"] = [9, 9]
        loco["wheel_target_delay_steps_range"] = [12, 12]
        loco["imu_obs_delay_steps"] = [3, 3]
        loco["leg_torque_lpf_tau_s"] = [0.008, 0.008]
        loco["leg_fb_delay_steps"] = [1, 1]
        loco["leg_vel_delay_steps"] = [3, 3]
        loco["wheel_backlash_deg"] = [0.8, 0.8]
        loco["wheel_armature"] = 0.005

    step_heights = tuple(float(v) for v in args.step_heights.split(",")) if args.step_heights else STEP_HEIGHTS
    speeds = tuple(float(v) for v in args.speeds.split(",")) if args.speeds else SPEEDS
    rob_heights = tuple(float(v) for v in args.heights.split(",")) if args.heights else HEIGHTS
    skews = tuple(float(v) for v in args.skews.split(",")) if args.skews else SKEWS
    cases = list(product(range(len(step_heights)), speeds, rob_heights, skews))

    batch = load_eval_batch(args.checkpoints, require_same_model=True)
    configure_eval_locomotion(loco, batch)
    env = StepUpEnv(
        TRAINING_DIR / batch.first_run["model"],
        len(cases) * len(batch.paths),
        episode_seconds=EVAL_S + 2.0,
        task_config=task,
        step_heights=step_heights,
        allow_body_slide=args.allow_body_slide,
    )
    env.eval_group_decoders = _build_group_decoders(batch, len(cases))
    policies = load_eval_policies(env, batch)
    raw = run_trials(env, policies, cases)

    rows = []
    for j, ckpt in enumerate(args.checkpoints):
        group = raw[j * len(cases):(j + 1) * len(cases)]
        by_step = {}
        by_contact = {"both_sync": [], "left_first": [], "right_first": [], "lower_stuck": []}
        climb_cases = []
        low_cases = []
        redline_pass = 0
        for i, ((h_idx, spd, rh, skew), vals) in enumerate(zip(cases, group, strict=True)):
            sh = step_heights[h_idx]
            (
                cl, se, pr, fl, avx, mx, mwz, ct, rt, ram, mpf, pimp, pp, prl,
                sth, smh, sp_p, sp_r, tl, tr, smax, min_l0,
            ) = vals
            cgroup, dt_lr = _classify_contact_group(tl, tr)
            lag_rec = bool(cl) if cgroup in ("left_first", "right_first") else None
            red_ok = (sth <= 80.0) and (smh > 0.03) and (sp_p < 45.0) and (sp_r < 45.0)
            redline_pass += int(red_ok)
            by_step.setdefault(sh, []).append((spd, cl, se, fl, red_ok, sth, smh))
            by_contact[cgroup].append((spd, cl, se, fl, lag_rec))
            if spd > 0.25:
                climb_cases.append((cl, fl, red_ok))
            else:
                low_cases.append((cl, se, fl, red_ok))
            rows.append(dict(
                checkpoint=str(ckpt),
                case_index=i,
                step_mm=round(sh * 1000.0, 1),
                cmd_speed_m_s=spd,
                approach_vx_m_s=round(avx, 4),
                height_m=rh,
                skew_rad=skew,
                climbed=bool(cl),
                safe_exit=bool(se),
                partial_retreat=bool(pr),
                fallen=bool(fl),
                contact_group=cgroup,
                lagging_wheel_recovered=lag_rec,
                wheel_load_dt_s=round(dt_lr, 3) if dt_lr is not None else None,
                single_side_sat_s=round(smax, 3),
                pre_contact_min_l0_m=round(min_l0, 4) if min_l0 < 5.0 else None,
                substep_max_abs_theta_deg=round(sth, 2),
                substep_min_leg_height_vmc_m=round(smh, 4) if smh < 5.0 else None,
                substep_max_abs_pitch_deg=round(sp_p, 2),
                substep_max_abs_roll_deg=round(sp_r, 2),
                redline_ok=red_ok,
                max_x_m=round(mx, 4),
                max_wheel_z_m=round(mwz, 4),
                climb_time_s=round(ct, 3) if np.isfinite(ct) else None,
                recovery_time_s=round(rt, 3) if np.isfinite(rt) else None,
                ramming_s=round(ram, 3),
                max_plate_force_n=round(mpf, 2),
                plate_impulse_ns=round(pimp, 4),
                peak_abs_pitch_deg=round(pp, 2),
                peak_abs_roll_deg=round(prl, 2),
            ))
        summary = []
        for sh, entries in sorted(by_step.items()):
            cl_ent = [e for e in entries if e[0] > 0.25]
            nc = sum(int(e[1]) for e in cl_ent)
            nf = sum(int(e[3]) for e in entries)
            max_th = max(e[5] for e in entries)
            min_hv = min(e[6] for e in entries)
            summary.append(f"{sh*1000:.0f}mm: climb={nc}/{len(cl_ent)} fell={nf} th={max_th:.0f}d h={min_hv*100:.1f}cm")
        print(f"{ckpt.name}: " + " | ".join(summary), flush=True)
        cl_tot = sum(int(c[0]) for c in climb_cases)
        lo_ok = sum(int(c[1] or c[0]) for c in low_cases)
        lo_fl = sum(int(c[2]) for c in low_cases)
        grp_str = []
        for gname in ("both_sync", "left_first", "right_first", "lower_stuck"):
            ge = [e for e in by_contact[gname] if e[0] > 0.25]
            if not ge:
                continue
            gcl = sum(int(e[1]) for e in ge)
            grp_str.append(f"{gname}={gcl}/{len(ge)}")
        print(
            f"  [summary] climb_total={cl_tot}/{len(climb_cases)} low_safe={lo_ok}/{len(low_cases)} "
            f"(low_fell={lo_fl}) redline_ok={redline_pass}/{len(cases)} | groups(climb): "
            + (", ".join(grp_str) if grp_str else "none"),
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--config", type=Path, default=TRAINING_DIR / "eval/profiles/flat_motion.toml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step-heights", type=str, default="0.10,0.15,0.18,0.20,0.22")
    parser.add_argument("--speeds", type=str, default="0.10,0.20,0.80,1.20,1.60")
    parser.add_argument("--heights", type=str, default="0.32")
    parser.add_argument("--skews", type=str, default="-0.14,0.0,0.14")
    parser.add_argument("--leg-torque-limit", type=float, default=20.0)
    parser.add_argument("--hw-timing", action="store_true")
    parser.add_argument("--split-base", action="store_true")
    parser.add_argument("--plate-fall-force", type=float, default=0.0)
    parser.add_argument("--allow-body-slide", action="store_true",
                        help="Allow chassis slide-on and 360-deg leg-wrap standup during step-up trials")
    args = parser.parse_args()
    gs.init(backend=gs.cuda, seed=123, logging_level="warning")
    try:
        evaluate(args)
    finally:
        gs.destroy()


if __name__ == "__main__":
    main()
