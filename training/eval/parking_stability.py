"""Compare flat-ground stop drift, settling and low-frequency oscillation."""

import argparse
import csv
from itertools import product
from math import isfinite, sin, tau
from pathlib import Path

import genesis as gs
import numpy as np
import torch
from scipy.signal import welch

from configs.schema import TRAINING_DIR
from eval.harness import configure_eval_locomotion, load_eval_batch, load_eval_policies
from eval.hardware_parking import WINDOW_SECONDS, parking_signal_metrics
from eval.paired_domains import pair_delays, pair_dynamics
from tasks.locomotion_env import WheelLegLocomotionEnv
from tasks.wheel_backlash import WheelBacklash


APPROACH_S = 2.0
PARK_S = 30.0
PUSH_AT_S = 10.0
PUSH_DURATION_S = 0.12
PITCH_TONE_AT_S = 18.0
PITCH_TONE_DURATION_S = 2.0
PITCH_TONE_HZ = 7.0
HEIGHT_M = 0.20
CASES = tuple(product((0.0, 0.30, -0.30), (0.0, 12.0, -12.0)))
PAIRED_CASES = ((0.0, 12.0), (0.35, -12.0))


class ParkingEvalEnv(WheelLegLocomotionEnv):
    push_wrench = None

    def _apply_external_wrench(self):
        if self.push_wrench is not None:
            self.robot.control_dofs_force(self.push_wrench, self.base_dofs)


def band_rms(values, dt):
    frequencies, density = welch(values, fs=1.0 / dt, nperseg=min(256, len(values)))
    selected = (frequencies >= 6.0) & (frequencies <= 8.0)
    return float(np.sqrt(density[selected].sum() * (frequencies[1] - frequencies[0])))


def recovery_time(displacement, speed, push_end, dt):
    recovered = (abs(displacement[push_end:]) <= 0.03) & (abs(speed[push_end:]) <= 0.04)
    stable = max(1, round(0.5 / dt))
    if recovered.size < stable:
        return None
    runs = np.convolve(recovered.astype(int), np.ones(stable, dtype=int), mode="valid")
    hits = np.flatnonzero(runs == stable)
    return float(hits[0] * dt) if hits.size else None


@torch.inference_mode()
def compare(args):
    batch = load_eval_batch(args.checkpoints, require_same_model=True)
    settings, run = batch.first_settings, batch.first_run
    task = settings["task"]
    locomotion = task["locomotion"]
    configure_eval_locomotion(locomotion, batch)
    locomotion["low_recovery"]["flat_episode_fraction"] = 0.0
    # The benchmark sets the same transmission profile for every checkpoint.
    locomotion["wheel_backlash_deg"] = []
    domains = args.paired_domains
    task["domain_randomization"]["enabled"] = domains > 0
    if domains:
        task["domain_randomization"]["nominal_probability"] = 0.0
    if args.timing_profile == "upper":
        for key in ("leg_target_delay_steps", "wheel_target_delay_steps_range",
                    "imu_obs_delay_steps", "leg_target_lpf_tau_s"):
            bounds = locomotion[key]
            if bounds:
                locomotion[key] = [bounds[-1], bounds[-1]]
    cases = tuple(case for case in PAIRED_CASES for _ in range(domains)) if domains else CASES
    clearances = getattr(args, "wheel_backlash_deg", None)
    profiles = (None,) if clearances is None else tuple(clearances)
    trials = tuple(product(batch.paths, profiles, cases))
    count = len(trials)
    cases_per_policy = len(profiles) * len(cases)
    preview_lane = ("flat", 0) if clearances is not None and locomotion["terrain"] != "plane" else None
    env = ParkingEvalEnv(
        TRAINING_DIR / run["model"], count, episode_seconds=APPROACH_S + PARK_S + 1.0,
        task_config=task, preview_lane=preview_lane,
    )
    if domains:
        pair_dynamics(env, domains, count // domains)
    env.begin_demo(HEIGHT_M, "flat")
    if domains:
        pair_delays(env, domains, count // domains)
    if clearances is not None:
        env.wheel_transmission = WheelBacklash(env, [clearance for _, clearance, _ in trials])
    policies = load_eval_policies(env, batch)
    approach = env.commands.new_tensor([case[0] for _, _, case in trials])
    push_force = env.commands.new_tensor([case[1] for _, _, case in trials])
    env.push_wrench = env.commands.new_zeros((count, 6))
    dt = env.control_dt
    ticks = round((APPROACH_S + PARK_S) / dt)
    trace = env.commands.new_zeros((ticks, count, 4))
    failed = torch.zeros(count, dtype=torch.bool, device=env.device)
    pitch_tone_nm = getattr(args, "pitch_tone_nm", 0.0)

    for tick in range(ticks):
        relative_time = tick * dt - APPROACH_S
        env.goals[:, 0] = approach if relative_time < 0.0 else 0.0
        pushing = PUSH_AT_S <= relative_time < PUSH_AT_S + PUSH_DURATION_S
        env.push_wrench[:, 0] = push_force if pushing else 0.0
        if pitch_tone_nm:
            tone_time = relative_time - PITCH_TONE_AT_S
            env.push_wrench[:, 4] = (
                pitch_tone_nm * sin(tau * PITCH_TONE_HZ * tone_time)
                if 0.0 <= tone_time < PITCH_TONE_DURATION_S else 0.0
            )
        velocity, angular_velocity, _, _ = env._base_state()
        env._advance_commands(velocity, angular_velocity)
        obs = env.get_observations()
        actions = torch.cat([
            policy(obs[i * cases_per_policy:(i + 1) * cases_per_policy]) for i, policy in enumerate(policies)
        ])
        _, _, done, extras = env.step(actions)
        failed |= done | extras["fallen"]
        velocity, angular_velocity, _, _ = env._base_state()
        if env.wheel_transmission is None:
            wheel = env.robot.get_dofs_velocity(env.wheel_dofs) * env.wheel_direction
        else:
            wheel = env.wheel_transmission.velocity
        trace[tick] = torch.stack((
            env.robot.get_pos()[:, 0], velocity[:, 0], env.wheel_radius * wheel.mean(dim=1),
            angular_velocity[:, 1],
        ), dim=1)

    trace = trace.cpu().numpy()
    rows = []
    # Allow braking and start-up transients to subside before scoring parked oscillation.
    reference = round((APPROACH_S + 1.0) / dt) - 1
    clean_window = slice(round((APPROACH_S + 3.0) / dt), round((APPROACH_S + 9.0) / dt))
    matched_window = slice(clean_window.start, clean_window.start + round(WINDOW_SECONDS / dt))
    push_end = round((APPROACH_S + PUSH_AT_S + PUSH_DURATION_S) / dt)
    recovery_window = slice(push_end, push_end + round(WINDOW_SECONDS / dt))
    for index, ((checkpoint, clearance, (speed, force)), fall) in enumerate(zip(trials, failed.tolist(), strict=True)):
        position, velocity, wheels, pitch_rate = trace[:, index].T
        delta = position - position[reference]
        matched_metrics = parking_signal_metrics(pitch_rate[matched_window], wheels[matched_window], dt)
        recovery_pitch_band = None
        if force != 0.0 and not fall:
            recovery_metrics = parking_signal_metrics(pitch_rate[recovery_window], wheels[recovery_window], dt)
            recovery_pitch_band = recovery_metrics["pitch_rate_4s_6_8hz_rms_rad_s"]
        rows.append({
            "checkpoint": str(checkpoint),
            "timing_profile": args.timing_profile,
            "approach_m_s": speed,
            "push_n": force,
            "failed": fall,
            "net_position_m": None if fall else float(delta[-1]),
            "peak_displacement_m": None if fall else float(abs(delta[reference:]).max()),
            "post_push_4s_abs_m": None if fall or force == 0.0 else float(abs(delta[recovery_window.stop - 1])),
            "wheel_6_8hz_rms_m_s": None if fall else band_rms(wheels[clean_window], dt),
            "pitch_rate_6_8hz_rms_rad_s": None if fall else band_rms(pitch_rate[clean_window], dt),
            "push_recovery_s": None if fall or force == 0.0 else recovery_time(delta, velocity, push_end, dt),
            "push_pitch_rate_4s_6_8hz_rms_rad_s": recovery_pitch_band,
            **{name: None if fall else value for name, value in matched_metrics.items()},
        })
        if domains:
            rows[-1]["domain_slot"] = index % domains
        if clearances is not None:
            rows[-1]["wheel_backlash_deg"] = clearance
        if pitch_tone_nm:
            tone_start = round((APPROACH_S + PITCH_TONE_AT_S) / dt)
            tone_end = tone_start + round(PITCH_TONE_DURATION_S / dt)
            after_tone = tone_end + round(2.0 / dt)
            rows[-1].update(
                pitch_tone_nm=pitch_tone_nm,
                tone_pitch_rate_6_8hz_rms_rad_s=None if fall else band_rms(pitch_rate[tone_start:tone_end], dt),
                post_tone_pitch_rate_6_8hz_rms_rad_s=(
                    None if fall else band_rms(pitch_rate[tone_end:after_tone], dt)
                ),
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Parking stability: {len(rows)} cases written to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--timing-profile", choices=("nominal", "upper"), default="nominal",
                        help="Use midpoint timing or the upper end of the training timing ranges")
    parser.add_argument("--paired-domains", type=int, default=0,
                        help="Repeat stopped and braking push cases in this many matched randomized domains per policy")
    parser.add_argument("--pitch-tone-nm", type=float, default=0.0,
                        help="Apply a 2 s, 7 Hz pitch torque 8 s after the forward push")
    parser.add_argument("--wheel-backlash-deg", nargs="+", type=float,
                        help="Sweep full wheel-side gear clearance in degrees, including 0 for the compliant control")
    parser.add_argument("--seed", type=int, help="Default seed is 271 for nominal tests and 1907 for paired domains")
    args = parser.parse_args()
    if args.paired_domains < 0:
        parser.error("--paired-domains must be nonnegative")
    if not isfinite(args.pitch_tone_nm) or args.pitch_tone_nm < 0.0:
        parser.error("--pitch-tone-nm must be finite and nonnegative")
    if args.wheel_backlash_deg and any(not isfinite(value) or value < 0.0 for value in args.wheel_backlash_deg):
        parser.error("--wheel-backlash-deg needs finite nonnegative values")
    seed = args.seed if args.seed is not None else 1907 if args.paired_domains else 271
    gs.init(backend=gs.cuda if args.backend == "cuda" else gs.cpu, seed=seed, logging_level="warning")
    try:
        compare(args)
    finally:
        gs.destroy()


if __name__ == "__main__":
    main()
