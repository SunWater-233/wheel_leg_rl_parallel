"""Compare bar recovery on single, double and complete SCUT courses."""

import argparse
import csv
from itertools import product
from pathlib import Path

import genesis as gs
import torch

from configs.schema import TRAINING_DIR
from eval.complex_terrain import AcceptanceEnv, HEIGHTS, SPEEDS, TIMEOUT_S, drive
from eval.harness import configure_eval_locomotion, load_eval_batch, load_eval_policies
from tasks.terrains.bar_recovery import BarRecovery


class BarTraceEnv(AcceptanceEnv):
    def _apply_controls(self, actions):
        self.trace_actions = actions
        return super()._apply_controls(actions)


def write_csv(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def compare(checkpoints, seeds, output, *, variants=(0, 1, 2), isolated=False):
    batch = load_eval_batch(checkpoints, require_same_model=True)
    task = batch.first_settings["task"]
    locomotion = task["locomotion"]
    configure_eval_locomotion(locomotion, batch)
    locomotion["low_recovery"]["flat_episode_fraction"] = 0.0
    locomotion["terrain_curriculum"]["staged_bars"] = True
    locomotion["terrain_curriculum"]["isolated_bars"] = isolated
    locomotion.update(scut_ground_scale=1.0, scut_ground_compound_fraction=0.10,
                      scut_ground_single_side_fraction=0.10)
    task["domain_randomization"]["enabled"] = False
    trials = [
        (str(checkpoint), level, reverse, speed, height)
        for checkpoint, level, reverse, speed, height
        in product(batch.paths, variants, (False, True), SPEEDS, HEIGHTS)
    ]
    cases = [("bars", reverse, speed, height) for _, _, reverse, speed, height in trials]
    course_levels = [level for _, level, _, _, _ in trials]
    results, traces = [], []
    for seed in seeds:
        locomotion["terrain_seed"] = seed
        gs.init(backend=gs.cuda, seed=123, logging_level="warning")
        try:
            env = BarTraceEnv(TRAINING_DIR / batch.first_run["model"], len(trials),
                                episode_seconds=TIMEOUT_S + 1, task_config=task)
            policies = load_eval_policies(env, batch)
            env.begin_courses(cases, variants=course_levels)
            recovery = BarRecovery(env)
            level = env.surface.new_tensor(course_levels)
            reverse = env.traversal_reverse.clone()
            direction = 1 - 2 * reverse.long()
            bar_center = torch.where((level == 0) | isolated, 0.0, -env.lanes.outer_bar_x)
            recovered_at = torch.zeros_like(env.commands[:, 0])

            def observe(tick, valid, x):
                ids = valid.nonzero(as_tuple=True)[0]
                if ids.numel():
                    recovery.observe(ids, level[ids], reverse[ids], valid[ids])
                    first = recovery.recovered[:, 0]
                    recovered_at.masked_fill_(first & (recovered_at == 0), tick * env.control_dt)
                approach = x * direction - bar_center
                near_bar = (valid & (approach >= -0.45) & (approach <= 0.75)).nonzero(as_tuple=True)[0]
                if not near_bar.numel():
                    return
                lin_vel, ang_vel, _, _ = env._base_state()
                wheel_speed = env.robot.get_dofs_velocity(env.wheel_dofs) * env.wheel_direction
                wheel_torque = env.robot.get_dofs_control_force(env.wheel_dofs) * env.wheel_direction
                wheel_targets = (env.trace_actions[:, 4:] * 10.0).clamp(-env.wheel_target_limit, env.wheel_target_limit)
                leg_targets = env._leg_position_targets(env.trace_actions)
                wheel_contact = env.robot.get_links_net_contact_force()[:, env.wheel_links]
                values = torch.cat((approach[:, None], lin_vel[:, :1], ang_vel[:, 1:2],
                                    env.pitch_deg[:, None], wheel_speed, wheel_torque, env.measured_heights,
                                    wheel_targets, wheel_contact[:, :, 2], wheel_contact.norm(dim=-1),
                                    leg_targets), dim=1)
                for i, sample in zip(near_bar.tolist(), values[near_bar].tolist(), strict=True):
                    traces.append((seed, *trials[i], tick * env.control_dt, *sample))

            timeout = env.lanes.isolated_bar_timeout_s if isolated else TIMEOUT_S
            outcomes = drive(env, policies, cases, observe=observe, timeout_seconds=timeout)
            for trial, outcome, recovery_time in zip(trials, outcomes, recovered_at.tolist(), strict=True):
                passed, fallen, timeout, elapsed, progress = outcome[:5]
                status = "crossed" if passed else "fall" if fallen else "timeout" if timeout else "left_lane"
                if isolated:
                    deadline = env.lanes.isolated_bar_timeout_s
                    recovery_time = recovery_time if 0 < recovery_time <= deadline + 1e-6 else 0.0
                    if recovery_time:
                        status = "crossed"
                    elif elapsed > deadline + 1e-6 or passed:
                        status = "timeout"
                    elapsed = recovery_time or min(elapsed, deadline)
                results.append((seed, *trial, recovery_time > 0, recovery_time or None, status, elapsed, progress))
        finally:
            gs.destroy()
    output.mkdir(parents=True, exist_ok=True)
    keys = ("terrain_seed", "checkpoint", "variant", "reverse", "speed_m_s", "leg_height_m")
    write_csv(output / "bar_recovery.csv", (*keys, "first_recovered", "first_recovered_at_s", "course_status",
                                           "elapsed_s", "progress_m"), results)
    write_csv(output / "bar_approach_trace.csv",
              (*keys, "time_s", "base_along_from_bar_m", "body_vx_m_s", "pitch_rate_rad_s", "pitch_deg",
               "left_wheel_rad_s", "right_wheel_rad_s", "left_control_nm", "right_control_nm",
               "left_leg_m", "right_leg_m", "left_wheel_target_rad_s", "right_wheel_target_rad_s",
               "left_vertical_contact_n", "right_vertical_contact_n", "left_contact_norm_n", "right_contact_norm_n",
               "leg_target_0_rad", "leg_target_1_rad", "leg_target_2_rad", "leg_target_3_rad"), traces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--terrain-seeds", type=int, nargs="+", default=(271, 311))
    parser.add_argument("--variants", type=int, choices=(0, 1, 2), nargs="+", default=(0, 1, 2))
    parser.add_argument("--isolated", action="store_true", help="Use the matching 4/5/6 cm single-bar profiles")
    args = parser.parse_args()
    compare(args.checkpoints, args.terrain_seeds, args.output, variants=args.variants, isolated=args.isolated)


if __name__ == "__main__":
    main()
