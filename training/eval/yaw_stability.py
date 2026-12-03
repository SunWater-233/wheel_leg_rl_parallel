"""Compare in-place left/right yaw rotation 10-25 Hz chatter and L/R asymmetry."""

import argparse
import csv
from itertools import product
from pathlib import Path

import genesis as gs
import numpy as np
import torch
from scipy.signal import welch

from configs.schema import TRAINING_DIR
from eval.harness import configure_eval_locomotion, load_eval_batch, load_eval_policies
from tasks.locomotion_env import WheelLegLocomotionEnv


RAMP_S = 1.0
HOLD_S = 4.0
HEIGHT_M = 0.20
YAW_RATES = (1.2, -1.2, 2.0, -2.0, 2.8, -2.8)


def band_rms(values, dt, fmin, fmax):
    frequencies, density = welch(
        values, fs=1.0 / dt, nperseg=min(128, len(values)))
    selected = (frequencies >= fmin) & (frequencies <= fmax)
    return float(np.sqrt(density[selected].sum() * (frequencies[1] - frequencies[0])))


def set_timing_profile(locomotion, profile):
    if profile == "hw20ms":
        locomotion["wheel_target_delay_steps"] = 10
        locomotion["wheel_target_delay_steps_range"] = [10, 10]
        locomotion["leg_target_delay_steps"] = [10, 10]
        locomotion["leg_target_lpf_tau_s"] = [0.012, 0.012]
        locomotion["imu_obs_delay_steps"] = [3, 3]
    elif profile == "upper":
        for key in ("leg_target_delay_steps", "wheel_target_delay_steps_range",
                    "imu_obs_delay_steps", "leg_target_lpf_tau_s"):
            bounds = locomotion[key]
            if bounds:
                locomotion[key] = [bounds[-1], bounds[-1]]


@torch.inference_mode()
def compare(args):
    batch = load_eval_batch(args.checkpoints, require_same_model=True)
    settings, run = batch.first_settings, batch.first_run
    task = settings["task"]
    locomotion = task["locomotion"]
    configure_eval_locomotion(locomotion, batch)
    locomotion["low_recovery"]["flat_episode_fraction"] = 0.0
    task["domain_randomization"]["enabled"] = False
    set_timing_profile(locomotion, args.timing_profile)

    trials = tuple(product(batch.paths, YAW_RATES))
    count = len(trials)
    env = WheelLegLocomotionEnv(
        TRAINING_DIR / run["model"], count, episode_seconds=RAMP_S + HOLD_S + 1.0, task_config=task
    )
    env.begin_demo(HEIGHT_M, "flat")
    policies = load_eval_policies(env, batch)
    target_wz = env.commands.new_tensor([wz for _, wz in trials])
    dt = env.control_dt
    ticks = round((RAMP_S + HOLD_S) / dt)
    trace = env.commands.new_zeros((ticks, count, 5))
    failed = torch.zeros(count, dtype=torch.bool, device=env.device)

    for tick in range(ticks):
        t_s = tick * dt
        scale = min(1.0, t_s / RAMP_S)
        env.goals[:, 0] = 0.0
        env.goals[:, 1] = target_wz * scale
        velocity, angular_velocity, _, _ = env._base_state()
        env._advance_commands(velocity, angular_velocity)
        obs = env.get_observations()
        actions = torch.cat([
            policy(obs[i * len(YAW_RATES):(i + 1) * len(YAW_RATES)]) for i, policy in enumerate(policies)
        ])
        _, _, done, extras = env.step(actions)
        failed |= done | extras["fallen"]
        _, angular_velocity, _, _ = env._base_state()
        trace[tick] = torch.stack((
            angular_velocity[:, 1],
            angular_velocity[:, 2],
            actions[:, 4] + actions[:, 5],
            actions[:, 4] - actions[:, 5],
            actions[:, :4].abs().mean(dim=1),
        ), dim=1)

    trace = trace.cpu().numpy()
    window = slice(round((RAMP_S + 0.5) / dt), ticks)
    rows = []
    for index, ((checkpoint, wz_cmd), fall) in enumerate(zip(trials, failed.tolist(), strict=True)):
        wy, wz_act, act_w_sum, act_w_diff, act_leg = trace[window, index].T
        rows.append({
            "checkpoint": str(checkpoint),
            "timing_profile": args.timing_profile,
            "cmd_wz": wz_cmd,
            "failed": fall,
            "mean_wz": None if fall else float(np.mean(wz_act)),
            "wy_10_25hz_rms": None if fall else band_rms(wy, dt, 10.0, 25.0),
            "wy_4_10hz_rms": None if fall else band_rms(wy, dt, 4.0, 10.0),
            "act_w_sum_10_25hz_rms": None if fall else band_rms(act_w_sum, dt, 10.0, 25.0),
            "act_w_diff_10_25hz_rms": None if fall else band_rms(act_w_diff, dt, 10.0, 25.0),
            "act_leg_10_25hz_rms": None if fall else band_rms(act_leg, dt, 10.0, 25.0),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Yaw stability: {len(rows)} cases written to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--timing-profile", choices=("nominal",
                        "hw20ms", "upper"), default="hw20ms")
    args = parser.parse_args()
    gs.init(backend=gs.cuda if args.backend ==
            "cuda" else gs.cpu, seed=271, logging_level="warning")
    try:
        compare(args)
    finally:
        gs.destroy()


if __name__ == "__main__":
    main()
