"""Measure matched four-second parking windows in 500 Hz CDC recordings."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import periodogram


CDC_PERIOD_MS = 2
WINDOW_SECONDS = 4.0
WHEEL_RADIUS_M = 0.058  # V0.2 output-axis encoder and wheel geometry.
CHASSIS_NORMAL = 3


def parking_signal_metrics(pitch_rate, wheel_speed, dt):
    """Use the same spectral bins over the same duration at either sample rate."""
    frequency, density = periodogram(pitch_rate, fs=1.0 / dt)
    df = frequency[1] - frequency[0]
    band = (frequency >= 6.0) & (frequency <= 8.0)
    high_band = (frequency >= 20.0) & (frequency <= 25.0)
    return {
        "pitch_rate_4s_rms_rad_s": float(np.sqrt(np.mean(pitch_rate**2))),
        "pitch_rate_4s_6_8hz_rms_rad_s": float(np.sqrt(density[band].sum() * df)),
        "pitch_rate_4s_20_25hz_rms_rad_s": float(np.sqrt(density[high_band].sum() * df)),
        "wheel_speed_4s_rms_m_s": float(np.sqrt(np.mean(wheel_speed**2))),
    }


def load_lqr_csv(path):
    setpoint_columns = ("vx_set_m_s", "vy_set_m_s", "wz_set_rad_s", "height_set_m")
    wheel_columns = ("left_wheel_velocity_rad_s", "right_wheel_velocity_rad_s")
    height_columns = ("left_leg_height_m", "right_leg_height_m")
    fields = ("timestamp_ms", "session", "gyro_y_rad_s", "chassis_mode", "fault_flags", "rl_flags",
              *setpoint_columns, *wheel_columns, *height_columns)
    with path.open(encoding="utf-8-sig") as source:
        log = np.genfromtxt(source, names=True, delimiter=",", usecols=fields, ndmin=1)
    return {
        "mcu_ms": log["timestamp_ms"],
        "session": log["session"],
        "pitch_rate": log["gyro_y_rad_s"],
        "chassis_mode": log["chassis_mode"],
        "fault_flags": log["fault_flags"],
        "rl_flags": log["rl_flags"],
        "setpoints": np.column_stack([log[name] for name in setpoint_columns]),
        "wheel_speed": np.column_stack([log[name] for name in wheel_columns]),
        "leg_height": np.column_stack([log[name] for name in height_columns]),
    }


def load_rl_observations(path, wheel_indices=(4, 5)):
    with np.load(path) as log:
        return {
            **{name: log[name] for name in ("mcu_ms", "chassis_mode", "fault_flags", "rl_flags",
                                           "setpoints", "leg_height")},
            "pitch_rate": log["gyro"][:, 1],
            "wheel_speed": log["motor_vel"][:, wheel_indices],
        }


def load_host_rl_run(directory):
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    if meta["dry_run"] or meta["gain_scale"] <= 0.0:
        raise ValueError(f"{directory.name} did not run with live RL actuation")
    calibration = meta["calibration"].copy()
    calibration.setdefault("parking_wheel_position_scale", [1.0, 1.0])
    wheels = tuple(calibration["policy_to_firmware_index"][4:6])
    log = load_rl_observations(directory / "obs_500hz.npz", wheel_indices=wheels)
    log["wheel_direction"] = calibration["joint_sign"][4:6]
    with np.load(directory / "obs_500hz.npz") as raw, np.load(directory / "dataset.npz") as control:
        seq = raw["seq"].astype(np.int64)
        source = control["obs_seq"].astype(np.int64)
        if not len(seq) or not len(source) or (np.diff(seq) <= 0).any() or (np.diff(source) < 0).any():
            raise ValueError(f"{directory.name} needs a monotonic observation sequence")
        last = np.searchsorted(source, seq, side="right") - 1
        source_index = np.minimum(np.searchsorted(seq, source), len(seq) - 1)
        sample_index = np.maximum(last, 0)
        source_present = seq[source_index] == source
        ms = log["mcu_ms"].astype(np.int64)
        age_ms = ms - ms[source_index[sample_index]]
        log["control_active"] = (
            (last >= 0) & source_present[sample_index] & control["rl_active_mask"][sample_index]
            & (age_ms >= 0) & (age_ms <= meta.get("obs_stale_ms", 50.0))
        )
    settings = {name: meta.get(name) for name in ("gain_scale", "control_dt", "leg_torque_limit",
                                                  "wheel_torque_limit", "model_xml_sha256",
                                                  "obs_stale_ms", "backend", "baud")}
    settings["calibration"] = calibration
    return log, meta.get("checkpoint_sha256"), settings


def analyze(log, rl_selected):
    """Ignore faults, other chassis modes, and gaps, then let each new stop settle for 1 s."""
    dt = CDC_PERIOD_MS / 1000.0
    settle_samples = round(1.0 / dt)
    window_samples = round(WINDOW_SECONDS / dt)
    vx, vy, wz, height = log["setpoints"].T
    pitch_rate = log["pitch_rate"]
    wheel_speed = (log["wheel_speed"] @ log.get("wheel_direction", (1.0, -1.0))) * (WHEEL_RADIUS_M / 2.0)
    leg_height = log["leg_height"]
    mcu_delta = np.diff(log["mcu_ms"].astype(np.int64)) % (2**32)
    session_change = log["session"][1:] != log["session"][:-1] if "session" in log else np.zeros_like(mcu_delta, bool)
    # Keep relative MCU time within a session and break windows on a reset or missing frame.
    step_ms = np.where(session_change | (mcu_delta >= 2**31), CDC_PERIOD_MS, mcu_delta)
    elapsed = np.r_[0, np.cumsum(step_ms)] / 1000.0
    normal = (log["chassis_mode"] == CHASSIS_NORMAL) & (log["fault_flags"] == 0) & (log["rl_flags"] == rl_selected)
    if "control_active" in log:
        normal &= log["control_active"]
    parked = (normal & (np.abs(vx) <= 0.02) & (np.abs(vy) <= 0.02) & (np.abs(wz) <= 0.05)
              & (np.abs(height - 0.20) <= 0.001) & np.isfinite(pitch_rate) & np.isfinite(wheel_speed)
              & np.isfinite(leg_height).all(axis=1))
    continues = (mcu_delta == CDC_PERIOD_MS) & ~session_change
    starts = np.flatnonzero(parked & ~np.r_[False, parked[:-1] & continues])
    stops = np.flatnonzero(parked & ~np.r_[parked[1:] & continues, False]) + 1
    windows = []
    for start, stop in zip(starts, stops, strict=True):
        start += settle_samples
        end = start + window_samples
        if end > stop:
            continue
        window = slice(start, end)
        windows.append({
            "start_s": float(elapsed[start]),
            "end_s": float(elapsed[end - 1] + dt),
            **parking_signal_metrics(pitch_rate[window], wheel_speed[window], dt),
            "pitch_rate_4s_abs_p95_rad_s": float(np.quantile(np.abs(pitch_rate[window]), 0.95)),
            "wheel_encoder_travel_span_4s_m": float(np.ptp(np.r_[0.0, np.cumsum(wheel_speed[window]) * dt])),
            "leg_height_4s_median_m": np.median(leg_height[window], axis=0).tolist(),
        })
    return {"samples": len(vx), "normal_samples": int(normal.sum()), "windows": windows}


def compare_rl_runs(paths):
    runs = {}
    settings = []
    for name, directory in zip(("baseline", "candidate"), paths, strict=True):
        log, checkpoint, control = load_host_rl_run(directory)
        run = analyze(log, rl_selected=1)
        if not run["windows"]:
            raise ValueError(f"{directory.name} needs a continuous five-second, fault-free active RL stop at 0.20 m")
        runs[name] = {"log_dir": str(directory.resolve()), "checkpoint_sha256": checkpoint, **run}
        settings.append(control)
    metrics = (
        "pitch_rate_4s_rms_rad_s", "pitch_rate_4s_6_8hz_rms_rad_s", "wheel_speed_4s_rms_m_s",
        "wheel_encoder_travel_span_4s_m",
    )
    comparison = {}
    for metric in metrics:
        stats = {}
        for name, run in runs.items():
            values = [window[metric] for window in run["windows"]]
            stats[name] = {"median": float(np.median(values)), "p90": float(np.quantile(values, 0.90))}
        comparison[metric] = stats
    return {"same_logged_control_settings": settings[0] == settings[1], "runs": runs, "comparison": comparison}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lqr_csv", type=Path, nargs="?", help="Tools/telemetry_capture.py CSV with SA down")
    parser.add_argument("--rl-observations", type=Path, help="obs_500hz.npz from an active rl_host_runner run")
    parser.add_argument("--rl-pair", type=Path, nargs=2, metavar=("BASELINE", "CANDIDATE"),
                        help="Compare two live rl_host_runner log directories")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    if args.rl_pair:
        if args.lqr_csv or args.rl_observations:
            parser.error("--rl-pair cannot be combined with LQR CSV or standalone observations")
        try:
            report = compare_rl_runs(args.rl_pair)
        except (OSError, KeyError, ValueError) as exc:
            parser.error(str(exc))
    else:
        if not args.lqr_csv:
            parser.error("Provide an LQR CSV or --rl-pair")
        report = {"lqr": analyze(load_lqr_csv(args.lqr_csv), rl_selected=0)}
        if args.rl_observations:
            report["rl"] = analyze(load_rl_observations(args.rl_observations), rl_selected=1)
        if any(not result["windows"] for result in report.values()):
            parser.error("Each recording needs a continuous five-second, fault-free normal-mode stop at 0.20 m")
    result = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
