"""Compare the logged left wheel angle scale with calibrated parking input."""

import argparse
import json
from itertools import product
from pathlib import Path

import genesis as gs
import numpy as np
import torch

from configs.schema import TRAINING_DIR
from eval.hardware_parking import parking_signal_metrics
from eval.harness import configure_eval_locomotion, load_eval_batch, load_eval_policies
from eval.landing_brake import LandingEnv, LandingLanes, STOP_S
from eval.paired_domains import pair_delays, pair_dynamics


LOGGED_LEFT_SCALE = 0.252
APPROACH_S = 12.0
STATIONARY_S = 8.0
HOLD_S = 0.30
APPROACH_SPEEDS = (0.65, 1.20)


def first_held(condition, samples):
    if len(condition) < samples:
        return None
    match = np.flatnonzero(np.convolve(condition, np.ones(samples, dtype=int), mode="valid") == samples)
    return int(match[0]) if len(match) else None


def summarize(trace, case, variant, speed, height, scale, dt, approach_speed):
    x, speed_x, pitch, roll, pitch_rate, wheels, request, anchored, loaded, safe, leg_torque = trace.T
    stop = np.flatnonzero(request)
    first_contact = np.flatnonzero(loaded > 0)
    both_contact = np.flatnonzero(loaded == 2)
    row = {"case": case, "left_position_scale": scale, "height_m": height,
           "approach_target_m_s": speed, "drop_m": LandingLanes.variations[variant][0],
           "skew": LandingLanes.variations[variant][1]}
    if case == "stationary":
        window = slice(round(3.0 / dt), round(7.0 / dt))
        row["failed"] = not bool(safe[:window.stop].all())
        row["drift_peak_m"] = float(abs(x[window] - x[window.start]).max()) if not row["failed"] else None
        if not row["failed"]:
            row.update(parking_signal_metrics(pitch_rate[window], wheels[window], dt))
        return row

    landed = bool(len(both_contact))
    row.update(released=bool(len(stop)), landed=landed, approach_measured_m_s=approach_speed)
    end = min(len(x), (int(first_contact[0]) if len(first_contact) else round(APPROACH_S / dt))
              + round(STOP_S / dt))
    row["failed"] = not bool(safe[:end].all())
    if not landed:
        return row
    start = int(first_contact[0])
    stop_start = max(start, int(stop[0])) if len(stop) else start
    hold = round(HOLD_S / dt)
    window = slice(start, end)
    anchor = np.flatnonzero((anchored[window] > 0) & (safe[window] > 0))
    settled = first_held(
        (abs(pitch[window]) < 5.0) & (roll[window] < 5.0) & (abs(speed_x[window]) < 0.15)
        & (request[window] > 0) & (loaded[window] == 2) & (safe[window] > 0),
        hold,
    )
    row.update(
        first_contact_s=start * dt,
        both_contact_delay_s=(int(both_contact[0]) - start) * dt,
        anchor_after_contact_s=float(anchor[0] * dt) if len(anchor) else None,
        settle_after_contact_s=settled * dt if settled is not None else None,
        peak_travel_m=float(abs(x[window] - x[start]).max()),
        peak_travel_after_release_m=float(abs(x[stop_start:end] - x[stop_start]).max()),
        peak_abs_pitch_deg=float(abs(pitch[window]).max()),
        peak_abs_roll_deg=float(roll[window].max()),
        peak_summed_abs_leg_torque_nm=float(leg_torque[start:min(end, start + round(0.5 / dt))].max()),
    )
    return row


@torch.inference_mode()
def run(args):
    batch = load_eval_batch([args.checkpoint])
    task = batch.first_settings["task"]
    settings = task["locomotion"]
    configure_eval_locomotion(settings, batch)
    if not settings["learned_parking"]:
        raise ValueError("The checkpoint must use learned parking")
    settings.update(terrain="transitions", terrain_seed=args.seed, command_speed_levels=APPROACH_SPEEDS,
                    transition_speed_levels=APPROACH_SPEEDS)
    settings["low_recovery"]["flat_episode_fraction"] = 0.0
    task["domain_randomization"]["enabled"] = args.randomized
    task["domain_randomization"]["nominal_probability"] = 0.0
    # Noise is disabled so the encoder scale is the only sensor difference in each pair.
    task["observation_noise"] = dict.fromkeys(task["observation_noise"], 0.0)
    settings["heading_hold"]["enabled"] = False
    cases = [("stationary", 0, 0.0, h) for h in (0.18, 0.20, 0.24)]
    cases += [("landing", k, speed, 0.20)
              for k, speed in product(range(2, len(LandingLanes.variations)), APPROACH_SPEEDS)]
    count = len(cases)
    total = 2 * count
    duration = APPROACH_S + STOP_S
    env = LandingEnv(TRAINING_DIR / batch.first_run["model"], total,
                     episode_seconds=duration + 1.0, task_config=task)
    env.collect_trace = False
    if args.randomized:
        pair_dynamics(env, count, 2)
    env.auto_commands = False
    for kind, variant, height in dict.fromkeys((kind, variant, height) for kind, variant, _, height in cases):
        env.demo_initial_height = height
        env.demo_surface = env.lanes.surfaces.index("flat" if kind == "stationary" else "transitions")
        env.demo_variant = variant
        ids = env.surface.new_tensor([i for i, (k, v, _, h) in enumerate(cases * 2)
                                      if (k, v, h) == (kind, variant, height)])
        env._reset_envs(ids)
    pair_delays(env, count, 2)
    scale = env.commands.new_ones((total, 2))
    scale[:count, 0] = LOGGED_LEFT_SCALE
    env.parking_reference.wheel_position_scale = scale
    policy, = load_eval_policies(env, batch)

    speed = env.commands.new_tensor([speed for _, _, speed, _ in cases] * 2)
    drop = env.commands.new_tensor([LandingLanes.variations[v][0] for _, v, _, _ in cases] * 2)
    skew = env.commands.new_tensor([LandingLanes.variations[v][1] for _, v, _, _ in cases] * 2)
    center_y = env.spawn_y.clone()
    alive = torch.ones_like(speed, dtype=torch.bool)
    released = torch.zeros_like(alive)
    first_touch_time = torch.full_like(speed, float("inf"))
    release_speed = torch.full_like(speed, float("nan"))
    dt = env.control_dt
    trace = env.commands.new_zeros((round(duration / dt), total, 11))
    for tick in range(len(trace)):
        env.goals[:, 0] = speed.masked_fill(released | ~alive, 0.0)
        velocity, angular_velocity, _, _ = env._base_state()
        env._advance_commands(velocity, angular_velocity)
        targets = env.commands[:, 0].clone()
        actions = policy(env.get_observations())
        _, _, done, extra = env.step(actions)
        alive &= ~(done | extra["fallen"])
        wheels = torch.stack([wheel.get_anchor_pos() for wheel in env.wheels], dim=1)
        edge = wheels[..., 0] - skew[:, None] * (wheels[..., 1] - center_y[:, None])
        release = alive & (drop > 0.0) & ~released & (edge.amax(1) >= 0.05)
        velocity = extra["landing_vel"]
        release_speed = torch.where(release, velocity[:, 0], release_speed)
        released |= release
        below_edge = (edge >= 0.05) & (wheels[..., 2] < (0.24 + env.wheel_radius - drop[:, None] / 2))
        loaded = (below_edge & (extra["landing_wheel_load"] > 5.0) & alive[:, None] & (drop[:, None] > 0)).sum(1)
        first_touch = (loaded > 0) & first_touch_time.isinf()
        first_touch_time.masked_fill_(first_touch, tick * dt)
        wheel_velocity = env.robot.get_dofs_velocity(env.wheel_dofs) * env.wheel_direction
        leg_torque = env.robot.get_dofs_control_force(env.leg_dofs).abs().sum(1)
        trace[tick] = torch.stack((
            extra["landing_pos"][:, 0], velocity[:, 0], extra["pitch_deg"], extra["posture"][:, 0],
            env._base_state()[1][:, 1], env.wheel_radius * wheel_velocity.mean(1),
            released & (targets.abs() < 0.05), env.parking_reference.valid, loaded, alive, leg_torque,
        ), dim=1)
        t = tick * dt
        complete = (~alive | (t >= first_touch_time + STOP_S)
                    | (first_touch_time.isinf() & (t >= APPROACH_S)))
        if t >= STATIONARY_S and bool(complete[drop > 0].all()):
            trace = trace[:tick + 1]
            break

    traces = trace.cpu().numpy()
    rows = []
    for group, scale_name in enumerate((LOGGED_LEFT_SCALE, 1.0)):
        for i, case in enumerate(cases):
            index = group * count + i
            measured = float(release_speed[index])
            row = summarize(traces[:, index], *case, scale_name, dt, measured if np.isfinite(measured) else None)
            rows.append({"pair": i, **row})
    report = {"checkpoint": str(args.checkpoint), "seed": args.seed, "randomized": args.randomized,
              "dt_s": dt, "cases": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"Parking wheel scale A/B saved {count} pairs to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=271)
    parser.add_argument("--randomized", action="store_true")
    args = parser.parse_args()
    gs.init(backend=gs.cuda, seed=args.seed, logging_level="warning")
    try:
        run(args)
    finally:
        gs.destroy()


if __name__ == "__main__":
    main()
