"""Flat-ground forward/reverse high-speed acceleration, steady-state, and braking benchmark."""

from __future__ import annotations

import argparse
import csv
from itertools import product
from math import ceil
from pathlib import Path

import genesis as gs
import numpy as np
import torch

from configs.schema import TRAINING_DIR, load_config
from eval.harness import configure_eval_locomotion, load_eval_batch, load_eval_policies
from tasks.locomotion_env import WheelLegLocomotionEnv

SPEEDS = (1.0, 1.5, 2.0, 2.5, -1.0, -1.5, -2.0, -2.5)
HEIGHTS = (0.20, 0.24)
LQR_MAX_ACC = 4.0
LAUNCH_S = 4.0
STEADY_START_S = 2.5
BRAKE_S = 3.5
HOLD_S = 0.24


class FlatSpeedEnv(WheelLegLocomotionEnv):
    def _after_step(self, extras, done, lin_vel, ang_vel):
        super()._after_step(extras, done, lin_vel, ang_vel)
        extras["speed_pos"] = self.robot.get_pos().clone()
        extras["speed_vel"] = lin_vel.clone()
        extras["speed_wheel_vel"] = self.robot.get_dofs_velocity(self.wheel_dofs) * self.wheel_direction
        extras["speed_wheel_torque"] = self.robot.get_dofs_control_force(self.wheel_dofs) * self.wheel_direction


def _lqr_reference_metrics(speed_mag: float) -> tuple[float, float, float]:
    """Analytical reference for LQR normal mode (MAX_VELOCITY=2.5 m/s, MAX_ACC=4.0 m/s^2)."""
    steady = min(abs(speed_mag), 2.5)
    t90 = 0.90 * steady / LQR_MAX_ACC
    brake_dist = steady * steady / (2.0 * LQR_MAX_ACC)
    return steady, t90, brake_dist


@torch.inference_mode()
def run_trials(env, policies, cases, *, slew: bool = False):
    env.auto_commands = False
    n = len(cases)
    n_models = len(policies)
    for height in dict.fromkeys(h for _, h in cases):
        env.demo_initial_height = height
        ids = env.all_envs.new_tensor(
            [j * n + i for j in range(n_models) for i, (_, h) in enumerate(cases) if h == height]
        )
        env._reset_envs(ids)

    cmd_speed = env.commands.new_tensor([s for s, _ in cases]).repeat(n_models)
    direction = cmd_speed.sign()
    speed_mag = cmd_speed.abs()
    total_envs = len(cmd_speed)

    dt = env.control_dt
    launch_steps = ceil(LAUNCH_S / dt)
    steady_start_step = ceil(STEADY_START_S / dt)
    brake_steps = ceil(BRAKE_S / dt)

    active = torch.ones(total_envs, dtype=torch.bool, device=env.device)
    fallen = torch.zeros_like(active)
    steady_vx_sum = torch.zeros(total_envs, device=env.device)
    steady_wheel_v_sum = torch.zeros(total_envs, device=env.device)
    steady_count = torch.zeros(total_envs, device=env.device)
    steady_height_err_sum = torch.zeros(total_envs, device=env.device)
    peak_vx = torch.zeros(total_envs, device=env.device)
    peak_pitch = torch.zeros(total_envs, device=env.device)
    peak_wheel_torque = torch.zeros(total_envs, device=env.device)
    sat_steps = torch.zeros(total_envs, device=env.device)
    total_steps = torch.zeros(total_envs, device=env.device)

    vx_hist = torch.zeros((launch_steps, total_envs), device=env.device)
    t_hist = torch.arange(1, launch_steps + 1, device=env.device, dtype=torch.float32) * dt

    # Phase 1: Launch & steady-state cruise
    for step in range(launch_steps):
        env.goals[:, 0] = cmd_speed.masked_fill(~active, 0.0)
        env.goals[:, 1] = 0.0
        lin_vel, ang_vel, _, _ = env._base_state()
        env._advance_commands(lin_vel, ang_vel, slew=slew)
        obs = env.get_observations()
        actions = torch.cat([policy(obs[j * n:(j + 1) * n]) for j, policy in enumerate(policies)])
        _, _, done, extra = env.step(actions)
        vel = extra["speed_vel"]
        along_v = vel[:, 0] * direction
        wheel_v = extra["speed_wheel_vel"].mean(dim=1) * env.wheel_radius * direction
        wheel_tau = extra["speed_wheel_torque"].abs().amax(dim=1)
        vx_hist[step] = along_v.masked_fill(~active, 0.0)
        peak_vx = torch.maximum(peak_vx, along_v.masked_fill(~active, 0.0))
        peak_pitch = torch.maximum(peak_pitch, extra["pitch_deg"].abs().masked_fill(~active, 0.0))
        peak_wheel_torque = torch.maximum(peak_wheel_torque, wheel_tau.masked_fill(~active, 0.0))
        sat_steps += (active & (wheel_tau >= 0.96 * env.wheel_torque_limit)).float()
        total_steps += active.float()
        if step >= steady_start_step:
            steady_vx_sum += along_v.masked_fill(~active, 0.0)
            steady_wheel_v_sum += wheel_v.masked_fill(~active, 0.0)
            steady_height_err_sum += (extra["leg_heights"].mean(dim=1) - env.commands[:, 2]).abs().masked_fill(~active, 0.0)
            steady_count += active.float()
        fallen |= active & extra["fallen"]
        active &= ~done

    steady_vx = steady_vx_sum / steady_count.clamp_min(1.0)
    steady_wheel_v = steady_wheel_v_sum / steady_count.clamp_min(1.0)
    steady_height_mae = steady_height_err_sum / steady_count.clamp_min(1.0)

    # Compute T90 to 90% of achieved steady-state speed (and to 90% of command speed)
    t90_self = torch.full((total_envs,), float("nan"), device=env.device)
    t90_cmd = torch.full((total_envs,), float("nan"), device=env.device)
    thresh_self = 0.90 * steady_vx.clamp_min(0.1)
    thresh_cmd = 0.90 * speed_mag
    for idx in range(total_envs):
        if fallen[idx]:
            continue
        hit_self = (vx_hist[:, idx] >= thresh_self[idx]).nonzero(as_tuple=True)[0]
        if hit_self.numel():
            t90_self[idx] = t_hist[hit_self[0]]
        hit_cmd = (vx_hist[:, idx] >= thresh_cmd[idx]).nonzero(as_tuple=True)[0]
        if hit_cmd.numel():
            t90_cmd[idx] = t_hist[hit_cmd[0]]

    # Phase 2: Throttle-release braking from steady-state cruise
    release_x = env.robot.get_pos()[:, 0].clone()
    release_v = (env._base_state()[0][:, 0] * direction).clamp_min(0.0)
    brake_active = active.clone()
    stopped = torch.zeros_like(active)
    still = torch.zeros(total_envs, dtype=torch.long, device=env.device)
    brake_dist = torch.zeros(total_envs, device=env.device)
    brake_time = torch.full((total_envs,), float("nan"), device=env.device)
    brake_peak_pitch = torch.zeros(total_envs, device=env.device)

    for step in range(brake_steps):
        t_b = (step + 1) * dt
        env.goals[:, 0] = 0.0
        env.goals[:, 1] = 0.0
        lin_vel, ang_vel, _, _ = env._base_state()
        env._advance_commands(lin_vel, ang_vel, slew=slew)
        obs = env.get_observations()
        actions = torch.cat([policy(obs[j * n:(j + 1) * n]) for j, policy in enumerate(policies)])
        _, _, done, extra = env.step(actions)
        pos = extra["speed_pos"]
        vel = extra["speed_vel"]
        pitch = extra["pitch_deg"].abs()
        roll = extra["posture"][:, 0]
        loaded = extra["wheel_contacts"].all(dim=1)
        travel = ((pos[:, 0] - release_x) * direction).clamp_min(0.0)
        brake_dist = torch.maximum(brake_dist, travel.masked_fill(~brake_active, 0.0))
        brake_peak_pitch = torch.maximum(brake_peak_pitch, pitch.masked_fill(~brake_active, 0.0))
        stable = brake_active & ~done & (vel[:, :2].norm(dim=1) <= 0.08) & (pitch <= 8.0) & (roll <= 8.0) & loaded
        still = torch.where(stable, still + 1, 0)
        settled = still >= round(HOLD_S / dt)
        brake_time = torch.where(settled & ~stopped, torch.full_like(brake_time, t_b), brake_time)
        stopped |= settled
        fallen |= brake_active & extra["fallen"]
        brake_active &= ~(done | settled)
        if not brake_active.any().item():
            break

    sat_ratio = sat_steps / total_steps.clamp_min(1.0)
    return torch.column_stack((
        fallen.float(),
        steady_vx,
        steady_wheel_v,
        peak_vx,
        t90_self,
        t90_cmd,
        release_v,
        stopped.float(),
        brake_dist,
        brake_time,
        peak_pitch,
        brake_peak_pitch,
        peak_wheel_torque,
        sat_ratio,
        steady_height_mae * 100.0,
    )).tolist()


def evaluate(args):
    config = load_config(args.config)
    task = config["task"]
    task["domain_randomization"]["enabled"] = False
    task["use_cad_split_base"] = args.split_base
    if args.split_base:
        task["use_cad_base_hull"] = False
    loco = task["locomotion"]
    loco["terrain"] = "plane"
    loco["terrain_traversal"] = False
    loco["low_recovery"]["flat_episode_fraction"] = 0.0
    loco["stationary_episode_fraction"] = 0.0
    loco["events"]["enabled"] = False
    loco["manual_forward_acceleration"] = LQR_MAX_ACC
    if args.hw_timing:
        loco["leg_target_delay_steps"] = [9, 9]
        loco["wheel_target_delay_steps_range"] = [12, 12]
        loco["imu_obs_delay_steps"] = [3, 3]
        loco["leg_torque_lpf_tau_s"] = [0.008, 0.008]
        loco["leg_fb_delay_steps"] = [1, 1]
        loco["leg_vel_delay_steps"] = [3, 3]
        loco["wheel_backlash_deg"] = [0.8, 0.8]
        loco["wheel_armature"] = 0.005

    speeds = tuple(float(v) for v in args.speeds.split(",")) if args.speeds else SPEEDS
    heights = tuple(float(v) for v in args.heights.split(",")) if args.heights else HEIGHTS
    cases = list(product(speeds, heights))

    batch = load_eval_batch(args.checkpoints, require_same_model=True)
    configure_eval_locomotion(loco, batch)
    env = FlatSpeedEnv(
        TRAINING_DIR / batch.first_run["model"],
        len(cases) * len(batch.paths),
        episode_seconds=LAUNCH_S + BRAKE_S + 2.0,
        task_config=task,
    )
    policies = load_eval_policies(env, batch)
    raw = run_trials(env, policies, cases, slew=args.slew)

    rows = []
    for j, ckpt in enumerate(args.checkpoints):
        group = raw[j * len(cases):(j + 1) * len(cases)]
        fwd_ratios = []
        fwd_t90_ratios = []
        for i, ((spd, h), vals) in enumerate(zip(cases, group, strict=True)):
            (fell, svx, swv, pvx, t90_s, t90_c, rel_v, stop_ok, bdist, btime,
             ppitch, bppitch, ptau, sat_r, hmae_cm) = vals
            lqr_v, lqr_t90, _ = _lqr_reference_metrics(spd)
            lqr_brake_matched = (rel_v * rel_v) / (2.0 * LQR_MAX_ACC)
            ratio = svx / lqr_v if lqr_v > 0 else 0.0
            t90_ratio = t90_s / lqr_t90 if np.isfinite(t90_s) and lqr_t90 > 0 else float("nan")
            if spd > 0:
                fwd_ratios.append(ratio)
                if np.isfinite(t90_ratio):
                    fwd_t90_ratios.append(t90_ratio)
            rows.append(dict(
                checkpoint=str(ckpt),
                case_index=i,
                cmd_speed_m_s=spd,
                direction="fwd" if spd > 0 else "rev",
                height_m=h,
                slew=args.slew,
                fallen=bool(fell),
                steady_vx_m_s=round(svx, 4),
                steady_wheel_v_m_s=round(swv, 4),
                lqr_ref_vx_m_s=round(lqr_v, 4),
                steady_ratio_vs_lqr=round(ratio, 4),
                peak_vx_m_s=round(pvx, 4),
                t90_self_s=round(t90_s, 4) if np.isfinite(t90_s) else None,
                t90_cmd_s=round(t90_c, 4) if np.isfinite(t90_c) else None,
                lqr_ref_t90_s=round(lqr_t90, 4),
                t90_ratio_vs_lqr=round(t90_ratio, 4) if np.isfinite(t90_ratio) else None,
                release_vx_m_s=round(rel_v, 4),
                stopped=bool(stop_ok),
                brake_dist_m=round(bdist, 4),
                lqr_ref_brake_dist_m=round(lqr_brake_matched, 4),
                brake_time_s=round(btime, 4) if np.isfinite(btime) else None,
                peak_pitch_deg=round(ppitch, 2),
                brake_peak_pitch_deg=round(bppitch, 2),
                peak_wheel_torque_nm=round(ptau, 3),
                wheel_torque_sat_frac=round(sat_r, 4),
                steady_leg_height_mae_cm=round(hmae_cm, 3),
            ))
        print(
            f"{ckpt.name}: fwd steady/LQR min={min(fwd_ratios):.3f} mean={np.mean(fwd_ratios):.3f}, "
            f"t90/LQR max={max(fwd_t90_ratios) if fwd_t90_ratios else float('nan'):.2f}x, "
            f"fell={sum(int(r[0]) for r in group)}/{len(group)}, "
            f"stopped={sum(int(r[7]) for r in group)}/{len(group)}",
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
    parser.add_argument("--speeds", type=str, default="")
    parser.add_argument("--heights", type=str, default="0.20,0.24")
    parser.add_argument("--slew", action="store_true", help="Apply 4.0 m/s^2 LQR-like acceleration ramp")
    parser.add_argument("--hw-timing", action="store_true", help="Apply hardware-matched LPF8 + delay + backlash")
    parser.add_argument("--split-base", action="store_true", help="Use split CAD base collision geometry")
    args = parser.parse_args()
    gs.init(backend=gs.cuda, seed=123, logging_level="warning")
    try:
        evaluate(args)
    finally:
        gs.destroy()


if __name__ == "__main__":
    main()
