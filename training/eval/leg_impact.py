"""Compare leg-height and roll recovery under repeatable asymmetric loads."""

import argparse
import csv
from itertools import product
from pathlib import Path
from typing import NamedTuple

import genesis as gs
import numpy as np
import torch
from genesis.utils.geom import transform_by_quat

from configs.schema import TRAINING_DIR
from eval.harness import configure_eval_locomotion, load_eval_batch, load_eval_policies
from tasks.locomotion_env import WheelLegLocomotionEnv


MOTION_COMMANDS = {
    "park": (0.0, 0.0),
    "forward": (0.6, 0.0),
    "turn": (0.0, 0.8),
    "arc": (0.6, 0.8),
}


class ImpactCase(NamedTuple):
    timing: str
    filter_ms: float
    leg_kp_scale: float
    leg_kd_scale: float
    motion: str
    load: tuple[float, float]


class LegImpactEnv(WheelLegLocomotionEnv):
    impact_active = False

    def _apply_external_wrench(self):
        if self.impact_active:
            torque_world = transform_by_quat(self.impact_torque_body, self.robot.get_quat().contiguous())
            self.impact_link.apply_external_wrench(self.impact_force_world[:, None, :], torque_world[:, None, :])


@torch.inference_mode()
def compare(args):
    batch = load_eval_batch(args.checkpoints, require_same_model=True)
    task = batch.first_settings["task"]
    locomotion = task["locomotion"]
    configure_eval_locomotion(locomotion, batch)
    locomotion["low_recovery"]["flat_episode_fraction"] = 0.0
    locomotion["leg_target_lpf_tau_s"] = [0.0, max(args.filter_ms) / 1000.0]
    task["domain_randomization"]["enabled"] = False

    if args.roll_torque_nm is None:
        load_pairs = ((force, force * lever) for force, lever in product(args.force_n, args.roll_lever_m))
    else:
        load_pairs = product(args.force_n, args.roll_torque_nm)
    loads = dict.fromkeys(load_pairs)
    cases = tuple(ImpactCase(*fields) for fields in product(
        ("nominal", "upper"), args.filter_ms, args.leg_kp_scale, args.leg_kd_scale, args.motion, loads,
    ))
    trials = tuple(product(batch.paths, cases))
    vary_kp = args.leg_kp_scale != [1.0]
    vary_kd = args.leg_kd_scale != [1.0]
    env = LegImpactEnv(
        TRAINING_DIR / batch.first_run["model"], len(trials), episode_seconds=5.0, task_config=task,
        batch_dofs_info=vary_kp or vary_kd,
    )
    env.begin_demo(0.20, "flat")
    policies = load_eval_policies(env, batch)
    if env.leg_lpf_alpha is not None:
        tau_s = env.commands.new_tensor([case.filter_ms / 1000.0 for _, case in trials])
        env.leg_lpf_alpha[:, 0] = env.physics_dt / (env.physics_dt + tau_s)
    if vary_kp:
        kp_scale = env.commands.new_tensor([case.leg_kp_scale for _, case in trials])[:, None]
        env.robot.set_dofs_kp(env.robot.get_dofs_kp(env.leg_dofs) * kp_scale, env.leg_dofs)
    if vary_kd:
        kd_scale = env.commands.new_tensor([case.leg_kd_scale for _, case in trials])[:, None]
        env.robot.set_dofs_kv(env.robot.get_dofs_kv(env.leg_dofs) * kd_scale, env.leg_dofs)

    upper = env.commands.new_tensor([case.timing == "upper" for _, case in trials], dtype=torch.bool)
    if env.leg_delay_steps is not None:
        env.leg_delay_steps[upper, 0] = env._leg_delay_bounds[1]
        env.wheel_delay_steps[upper, 0] = env._wheel_delay_bounds[1]
    if env.imu_obs_delay_steps is not None:
        env.imu_obs_delay_steps[upper] = env._imu_delay_bounds[1]

    dt = env.control_dt
    start, release, end = (round(s / dt) for s in (1.8, 1.9, 3.2))
    env.impact_link = env.robot.get_link("base_link")
    env.impact_force_world = env.commands.new_zeros((len(trials), 3))
    env.impact_torque_body = torch.zeros_like(env.impact_force_world)
    force_torque = env.commands.new_tensor([case.load for _, case in trials])
    env.impact_force_world[:, 2] = -force_torque[:, 0]
    env.impact_torque_body[:, 0] = force_torque[:, 1]
    motion = env.commands.new_tensor([MOTION_COMMANDS[case.motion] for _, case in trials])
    trace = env.commands.new_zeros((end, len(trials), 9))
    env.goals[:, :2] = motion
    env.goals[:, 2] = 0.20
    for tick in range(end):
        env.impact_active = start <= tick < release
        lin_vel, ang_vel, _, _ = env._base_state()
        env._advance_commands(lin_vel, ang_vel)
        obs = env.get_observations()
        actions = torch.cat([policy(obs[i * len(cases):(i + 1) * len(cases)]) for i, policy in enumerate(policies)])
        _, _, done, extras = env.step(actions)
        _, ang_vel, gravity, _ = env._base_state()
        roll_deg = torch.rad2deg(torch.atan2(-gravity[:, 1], -gravity[:, 2]))
        trace[tick, :, :2] = extras["leg_heights"]
        trace[tick, :, 2] = ang_vel[:, 1]
        trace[tick, :, 3] = extras["pitch_deg"]
        trace[tick, :, 4] = extras["leg_saturated"]
        trace[tick, :, 5] = done | extras["fallen"]
        trace[tick, :, 6] = roll_deg
        trace[tick, :, 7] = ang_vel[:, 0]
        trace[tick, :, 8] = ~extras["wheel_contacts"].all(dim=1)

    pre = slice(start - round(0.5 / dt), start)
    compression_window = slice(start, release + round(0.5 / dt))
    stable_samples = max(1, round(0.10 / dt))
    trace = trace.cpu().numpy()
    unloaded = {
        (checkpoint, case): trace[:, i]
        for i, (checkpoint, case) in enumerate(trials)
        if case.load == (0.0, 0.0) and not trace[:, i, 5].any()
    }
    rows = []
    for i, (checkpoint, case) in enumerate(trials):
        force_n, roll_torque_nm = case.load
        series = trace[:, i]
        reference = unloaded.get((checkpoint, case._replace(load=(0.0, 0.0))))
        heights_ref = reference[:, :2] if reference is not None else np.median(series[pre, :2], axis=0)
        error_mm = (heights_ref - series[:, :2]) * 1000.0
        roll_ref = reference[:, 6] if reference is not None else np.median(series[pre, 6])
        vx_command, yaw_command = MOTION_COMMANDS[case.motion]
        fell = bool(series[:, 5].any())
        if fell:
            drop_l, drop_r = None, None
            recovery_ms = None
        else:
            drop_l, drop_r = np.maximum(error_mm[compression_window].max(axis=0), 0.0)
            within_band = np.max(np.abs(error_mm[release:]), axis=1) <= 10.0
            stable = np.convolve(within_band, np.ones(stable_samples), mode="valid")
            recovered = np.flatnonzero(stable == stable_samples)
            disturbed = case.load != (0.0, 0.0)
            recovery_ms = round((recovered[0] + 1) * dt * 1000) if disturbed and recovered.size else None
        rows.append({
            "checkpoint": str(checkpoint),
            "timing_profile": case.timing,
            "filter_ms": case.filter_ms,
            "leg_kp_scale": case.leg_kp_scale,
            "leg_kd_scale": case.leg_kd_scale,
            "motion": case.motion,
            "forward_m_s": vx_command,
            "yaw_rad_s": yaw_command,
            "force_n": force_n,
            "roll_torque_nm": roll_torque_nm,
            "reference": "matched_unloaded" if reference is not None else "pre_impact",
            "drop_left_mm": drop_l,
            "drop_right_mm": drop_r,
            "peak_height_gap_error_mm": None if fell else float(np.max(np.abs(np.diff(error_mm[compression_window], axis=1)))),
            "release_to_recovery_ms": recovery_ms,
            "pre_pitch_rate_rms_rad_s": float(np.sqrt(np.mean(series[pre, 2] ** 2))),
            "peak_pitch_deg": float(np.max(np.abs(series[start:, 3]))),
            "peak_roll_error_deg": None if fell else float(np.max(np.abs((series[:, 6] - roll_ref)[compression_window]))),
            "peak_roll_rate_rad_s": float(np.max(np.abs(series[compression_window, 7]))),
            "wheel_contact_loss_ticks": int(series[compression_window, 8].sum()),
            "torque_limit_ticks": int(series[start:, 4].sum()),
            "fell": fell,
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Leg impact: {len(rows)} cases written to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--force-n", nargs="+", type=float, default=[0.0, 60.0, 120.0])
    parser.add_argument("--filter-ms", nargs="+", type=float, default=[0.0, 4.0, 8.0, 14.0])
    parser.add_argument("--leg-kp-scale", nargs="+", type=float, default=[1.0])
    parser.add_argument("--leg-kd-scale", nargs="+", type=float, default=[1.0])
    parser.add_argument("--motion", nargs="+", choices=tuple(MOTION_COMMANDS), default=["park"])
    roll = parser.add_mutually_exclusive_group()
    roll.add_argument("--roll-lever-m", nargs="+", type=float, default=[0.12], help="Roll lever arm for each downward force")
    roll.add_argument("--roll-torque-nm", nargs="+", type=float, help="Roll torques applied independently of downward force")
    args = parser.parse_args()
    if not all(np.isfinite(f) and f >= 0.0 for f in args.force_n):
        parser.error("--force-n requires finite nonnegative loads")
    if not all(np.isfinite(t) and 0.0 <= t <= 50.0 for t in args.filter_ms):
        parser.error("--filter-ms requires time constants in [0, 50] ms")
    if not all(np.isfinite(gain) and gain >= 0.0 for gain in args.leg_kp_scale + args.leg_kd_scale):
        parser.error("leg gain scales must be finite and nonnegative")
    if not all(np.isfinite(lever) for lever in args.roll_lever_m):
        parser.error("--roll-lever-m requires finite values")
    if args.roll_torque_nm is not None and not all(np.isfinite(torque) for torque in args.roll_torque_nm):
        parser.error("--roll-torque-nm requires finite values")
    gs.init(backend=gs.cuda if args.backend == "cuda" else gs.cpu, seed=271, logging_level="warning")
    try:
        compare(args)
    finally:
        gs.destroy()


if __name__ == "__main__":
    main()
