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
from scipy.signal import butter, sosfiltfilt

from configs.schema import TRAINING_DIR
from eval.harness import configure_eval_locomotion, load_eval_batch, load_eval_policies
from tasks.locomotion_env import WheelLegLocomotionEnv
from tasks.randomization.leg_roll_impact import apply_angular_kick


MOTION_COMMANDS = {
    "park": (0.0, 0.0),
    "forward": (0.6, 0.0),
    "turn": (0.0, 0.8),
    "arc": (0.6, 0.8),
}


class Load(NamedTuple):
    name: str
    down_n: float = 0.0
    roll_nm: float = 0.0
    forward_n: float = 0.0
    lateral_n: float = 0.0
    seconds: float = 0.10
    ramp: float = 0.0
    roll_kick: float = 0.0
    pitch_kick: float = 0.0


SUPPORT_LOADS = {
    "screen": (
        Load("unloaded"),
        Load("vertical", 120.0),
        Load("asymmetric", 145.0, 17.0, seconds=0.12),
        Load("asymmetric", 145.0, -17.0, seconds=0.12),
        Load("roll", roll_nm=19.0, seconds=0.16),
        Load("sustained", 105.0, seconds=0.48, ramp=0.20),
        Load("push", lateral_n=-35.0, seconds=0.24, ramp=0.15),
    ),
    "holdout": (
        Load("unloaded"),
        Load("vertical", 175.0, seconds=0.15, ramp=0.24),
        Load("asymmetric", 160.0, -23.0, seconds=0.07),
        Load("roll", roll_nm=-25.0, seconds=0.22),
        Load("sustained", 130.0, 13.0, seconds=0.62, ramp=0.30),
        Load("push", forward_n=-22.0, lateral_n=32.0, seconds=0.28, ramp=0.24),
        Load("combined", 100.0, -9.0, 15.0, 20.0, 0.36, 0.18),
    ),
    "stress": (
        Load("unloaded"),
        Load("vertical", 255.0, seconds=0.075),
        Load("asymmetric", 245.0, 43.0, seconds=0.065),
        Load("asymmetric", 245.0, -43.0, seconds=0.065),
        Load("roll", roll_nm=61.0, seconds=0.055),
        Load("sustained", 172.0, -28.0, seconds=0.39, ramp=0.25),
        Load("combined", 160.0, 24.0, -20.0, 39.0, 0.14, 0.17),
    ),
    "angular": (
        Load("unloaded"),
        Load("angular", seconds=0.02, roll_kick=1.8),
        Load("angular", seconds=0.02, roll_kick=-2.6),
        Load("angular", seconds=0.02, roll_kick=3.2, pitch_kick=-0.9),
        Load("angular", seconds=0.02, roll_kick=-3.8, pitch_kick=0.7),
        Load("combined", 190.0, 28.0, seconds=0.09, roll_kick=1.65),
        Load("combined", 190.0, -28.0, seconds=0.09, roll_kick=-1.65),
    ),
}


class ImpactCase(NamedTuple):
    timing: str
    filter_ms: float
    leg_kp_scale: float
    leg_kd_scale: float
    motion: str
    height: float
    load: Load


class LegImpactEnv(WheelLegLocomotionEnv):
    impact_scale = None
    physics_trace = None

    def _apply_external_wrench(self):
        if self.impact_scale is not None:
            torque_world = transform_by_quat(self.impact_torque_body, self.robot.get_quat().contiguous())
            scale = self.impact_scale[:, None, None]
            self.impact_link.apply_external_wrench(
                self.impact_force_world[:, None, :] * scale, torque_world[:, None, :] * scale)

    def _physics_step(self):
        super()._physics_step()
        if self.physics_trace is not None:
            _, angular, gravity, _ = self._base_state()
            heights, _ = self._leg_projections(gravity)
            sample = self.physics_trace[self.physics_sample]
            sample[:, :2] = heights
            sample[:, 2] = angular[:, 0]
            sample[:, 3:7] = self.robot.get_dofs_control_force(self.leg_dofs)
            sample[:, 7:11] = self.robot.get_dofs_velocity(self.leg_dofs)
            self.physics_sample += 1


@torch.inference_mode()
def compare(args):
    batch = load_eval_batch(args.checkpoints, require_same_model=True)
    task = batch.first_settings["task"]
    locomotion = task["locomotion"]
    configure_eval_locomotion(locomotion, batch)
    locomotion["low_recovery"]["flat_episode_fraction"] = 0.0
    locomotion["leg_target_lpf_tau_s"] = [0.0, max(args.filter_ms) / 1000.0]
    if args.leg_torque_lpf_ms > 0.0 or args.leg_fb_delay_steps > 0 or args.leg_vel_delay_steps > 0:
        tau_s = args.leg_torque_lpf_ms / 1000.0
        locomotion["leg_torque_lpf_tau_s"] = [tau_s, tau_s]
        locomotion["leg_fb_delay_steps"] = [args.leg_fb_delay_steps, args.leg_fb_delay_steps]
        locomotion["leg_vel_delay_steps"] = [args.leg_vel_delay_steps, args.leg_vel_delay_steps]
    task["domain_randomization"]["enabled"] = False

    if args.support_suite:
        loads = SUPPORT_LOADS[args.support_suite]
        heights = {
            "screen": (0.20, 0.26),
            "holdout": (0.18, 0.23),
            "stress": (0.20, 0.23),
            "angular": (0.20, 0.23),
        }[args.support_suite]
    elif args.roll_torque_nm is None:
        load_pairs = ((force, force * lever) for force, lever in product(args.force_n, args.roll_lever_m))
    else:
        load_pairs = product(args.force_n, args.roll_torque_nm)
    if not args.support_suite:
        heights = (0.20,)
        loads = tuple(Load("unloaded" if pair == (0.0, 0.0) else "impulse", *pair)
                      for pair in dict.fromkeys(load_pairs))
    cases = tuple(ImpactCase(*fields) for fields in product(
        ("nominal", "upper"), args.filter_ms, args.leg_kp_scale, args.leg_kd_scale, args.motion, heights, loads,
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
        if env.leg_actuator is None:
            env.robot.set_dofs_kp(env.robot.get_dofs_kp(env.leg_dofs) * kp_scale, env.leg_dofs)
        else:
            env.leg_actuator.kp.mul_(kp_scale)
    if vary_kd:
        kd_scale = env.commands.new_tensor([case.leg_kd_scale for _, case in trials])[:, None]
        if env.leg_actuator is None:
            env.robot.set_dofs_kv(env.robot.get_dofs_kv(env.leg_dofs) * kd_scale, env.leg_dofs)
        else:
            env.leg_actuator.kv.mul_(kd_scale)

    upper = env.commands.new_tensor([case.timing == "upper" for _, case in trials], dtype=torch.bool)
    if env.leg_delay_steps is not None:
        env.leg_delay_steps[upper, 0] = env._leg_delay_bounds[1]
        env.wheel_delay_steps[upper, 0] = env._wheel_delay_bounds[1]
    if env.imu_obs_delay_steps is not None:
        env.imu_obs_delay_steps[upper] = env._imu_delay_bounds[1]

    dt = env.control_dt
    start, end = (round(s / dt) for s in ((2.2, 4.1) if args.support_suite else (1.8, 3.2)))
    env.impact_link = env.robot.get_link("base_link")
    env.impact_force_world = env.commands.new_tensor(
        [(case.load.forward_n, case.load.lateral_n, -case.load.down_n) for _, case in trials])
    env.impact_torque_body = env.commands.new_tensor([(case.load.roll_nm, 0.0, 0.0) for _, case in trials])
    durations = [max(1, round(case.load.seconds / dt)) for _, case in trials]
    duration = env.commands.new_tensor(durations)
    ramp = (duration * env.commands.new_tensor([case.load.ramp for _, case in trials])).clamp_min_(1.0)
    kicks = env.commands.new_tensor([(case.load.roll_kick, case.load.pitch_kick) for _, case in trials])
    kick_ids = kicks.ne(0.0).any(dim=1).nonzero(as_tuple=True)[0]
    if args.support_suite:
        env.physics_sample = 0
        env.physics_trace = env.commands.new_zeros((end * env.decimation, len(trials), 11))
    motion = env.commands.new_tensor([MOTION_COMMANDS[case.motion] for _, case in trials])
    trace = env.commands.new_zeros((end, len(trials), 9))
    env.goals[:, :2] = motion
    env.goals[:, 2] = env.commands.new_tensor([case.height for _, case in trials])
    for tick in range(end):
        if tick == start and kick_ids.numel():
            apply_angular_kick(env.robot, env.base_dofs, kick_ids, kicks[kick_ids, 0], kicks[kick_ids, 1])
        if start <= tick < start + max(durations):
            elapsed = tick - start
            env.impact_scale = torch.minimum((elapsed + 1) / ramp, (duration - elapsed) / ramp).clamp_(0.0, 1.0)
        else:
            env.impact_scale = None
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
    stable_samples = max(1, round(0.10 / dt))
    trace = trace.cpu().numpy()
    physics = None if env.physics_trace is None else env.physics_trace.cpu().numpy()
    unloaded = {
        (checkpoint, case): i
        for i, (checkpoint, case) in enumerate(trials)
        if case.load.name == "unloaded" and not trace[:, i, 5].any()
    }
    band = butter(3, (8.0, 16.0), fs=1.0 / env.physics_dt, btype="bandpass", output="sos") if physics is not None else None
    rows = []
    for i, (checkpoint, case) in enumerate(trials):
        release = start + durations[i]
        compression_window = slice(start, release + round(0.5 / dt))
        series = trace[:, i]
        ref_i = unloaded.get((checkpoint, case._replace(load=Load("unloaded"))))
        reference = trace[:, ref_i] if ref_i is not None else None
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
            disturbed = case.load.name != "unloaded"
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
            "height_m": case.height,
            "load": case.load.name,
            "force_n": case.load.down_n,
            "roll_torque_nm": case.load.roll_nm,
            "forward_force_n": case.load.forward_n,
            "lateral_force_n": case.load.lateral_n,
            "load_duration_s": durations[i] * dt,
            "roll_kick_rad_s": case.load.roll_kick,
            "pitch_kick_rad_s": case.load.pitch_kick,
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
        if physics is not None:
            ring = slice(round((release * dt + 0.12) / env.physics_dt),
                         round((release * dt + 0.52) / env.physics_dt))
            measured = physics[:, i]
            high_error = measured[:, :3] - physics[:, ref_i, :3] if ref_i is not None else measured[:, :3]
            ring_data = np.column_stack((high_error[:, 2], 1000 * (high_error[:, 0] - high_error[:, 1])))
            residual = sosfiltfilt(band, ring_data, axis=0)[ring]
            wx, gap = np.sqrt(np.mean(residual ** 2, axis=0))
            actuation = sosfiltfilt(band, measured[:, 3:11], axis=0)[ring]
            band_power = np.sum(actuation[:, :4] * actuation[:, 4:], axis=1)
            rows[-1].update({
                "roll_rate_ring_8_16hz_rad_s": None if fell else wx,
                "leg_gap_ring_8_16hz_mm": None if fell else gap,
                "height_mae_recovery_mm": None if fell else float(np.mean(np.abs(error_mm[release:]))),
                "height_overshoot_mm": None if fell else float(max(0.0, -error_mm[release:].min())),
                "peak_leg_torque_nm": float(np.max(np.abs(measured[start * env.decimation:, 3:7]))),
                "peak_roll_rate_500hz_rad_s": float(np.max(np.abs(measured[start * env.decimation:, 2]))),
                "leg_ring_signed_power_8_16hz_w": None if fell else float(band_power.mean()),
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
    parser.add_argument("--leg-torque-lpf-ms", type=float, default=0.0)
    parser.add_argument("--leg-fb-delay-steps", type=int, default=0)
    parser.add_argument("--leg-vel-delay-steps", type=int, default=0)
    parser.add_argument("--leg-kp-scale", nargs="+", type=float, default=[1.0])
    parser.add_argument("--leg-kd-scale", nargs="+", type=float, default=[1.0])
    parser.add_argument("--motion", nargs="+", choices=tuple(MOTION_COMMANDS), default=["park"])
    parser.add_argument("--support-suite", choices=tuple(SUPPORT_LOADS))
    roll = parser.add_mutually_exclusive_group()
    roll.add_argument("--roll-lever-m", nargs="+", type=float, default=[0.12], help="Roll lever arm for each downward force")
    roll.add_argument("--roll-torque-nm", nargs="+", type=float, help="Roll torques applied independently of downward force")
    args = parser.parse_args()
    if not all(np.isfinite(f) and f >= 0.0 for f in args.force_n):
        parser.error("--force-n requires finite nonnegative loads")
    if not all(np.isfinite(t) and 0.0 <= t <= 50.0 for t in args.filter_ms):
        parser.error("--filter-ms requires time constants in [0, 50] ms")
    if not (np.isfinite(args.leg_torque_lpf_ms) and 0.0 <= args.leg_torque_lpf_ms <= 50.0):
        parser.error("--leg-torque-lpf-ms requires a time constant in [0, 50] ms")
    if not (0 <= args.leg_fb_delay_steps <= 6 and 0 <= args.leg_vel_delay_steps <= 6):
        parser.error("--leg-fb-delay-steps and --leg-vel-delay-steps must be in [0, 6]")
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
