"""Compare V0.2 policies on the same held-out, full-length SCUT lanes."""

import argparse
import csv
from itertools import product
from pathlib import Path

import genesis as gs
import torch

from configs.schema import TRAINING_DIR
from eval.harness import configure_eval_locomotion, load_eval_batch, load_eval_policies
from eval.paired_domains import pair_delays, pair_dynamics
from tasks.locomotion_env import WheelLegLocomotionEnv
from tasks.terrains.lanes import ScutGroundLanes


SURFACES = ('rough_slope', 'staggered_bars', 'stairs', 'inv_stairs_high',
            'rough', 'bars', 'single_side_bars_left', 'single_side_bars_right')
SPEEDS = (0.65, 0.80)
HEIGHTS = (0.18, 0.24)
COURSE_END_X = ScutGroundLanes.course_end_x
TIMEOUT_S = ScutGroundLanes.course_timeout_s


class AcceptanceEnv(WheelLegLocomotionEnv):
    def begin_courses(self, cases, *, variants=None):
        self.auto_commands = False
        if variants is None:
            variants = [self.lanes.variants - 1] * len(cases)
        trials = tuple(zip(cases, variants, strict=True))
        for case, variant in dict.fromkeys(trials):
            surface, reverse, speed, height = case
            self.demo_initial_height = height
            self.demo_surface = self.lanes.surfaces.index(surface)
            self.demo_reverse = reverse
            self.demo_variant = variant
            ids = self.surface.new_tensor([i for i, other in enumerate(trials) if other == (case, variant)])
            self._reset_envs(ids)
            self.goals[ids, 0] = -speed if reverse else speed


@torch.inference_mode()
def drive(env, policies, cases, *, observe=None, timeout_seconds=TIMEOUT_S):
    """Measure only the first attempt, stopping metrics at the far edge or first reset."""
    direction = env.commands.new_tensor([-1.0 if reverse else 1.0 for _, reverse, _, _ in cases])
    active = torch.ones_like(direction, dtype=torch.bool)
    passed = torch.zeros_like(active)
    fallen = torch.zeros_like(active)
    ticks = torch.zeros_like(direction)
    peak_pitch = torch.zeros_like(direction)
    peak_roll = torch.zeros_like(direction)
    peak_drift = torch.zeros_like(direction)
    progress = torch.zeros_like(direction)
    speed_error = torch.zeros_like(direction)
    speed_samples = torch.zeros_like(direction)
    spawn_x, spawn_y = env.spawn_x.clone(), env.spawn_y.clone()
    count = len(cases) // len(policies)
    for tick in range(1, round(timeout_seconds / env.control_dt) + 1):
        lin_vel, ang_vel, _, _ = env._base_state()
        env._advance_commands(lin_vel, ang_vel)
        obs = env.get_observations()
        actions = torch.cat([policy(obs[i * count:(i + 1) * count]) for i, policy in enumerate(policies)])
        target = env.commands[:, 0].clone()
        _, _, done, extras = env.step(actions)
        x, y, _ = env.robot.get_pos().unbind(1)
        valid = active & ~done
        if observe is not None:
            observe(tick, valid, x)
        reached = valid & (direction * x >= COURSE_END_X)
        peak_pitch = torch.maximum(peak_pitch, extras['pitch_deg'].abs().masked_fill(~active, 0))
        peak_roll = torch.maximum(peak_roll, extras['posture'][:, 0].masked_fill(~active, 0))
        peak_drift = torch.maximum(peak_drift, (y - spawn_y).abs().masked_fill(~valid, 0))
        progress = torch.maximum(progress, (direction * (x - spawn_x)).masked_fill(~valid, 0))
        if tick * env.control_dt >= 1.5:
            vx = env._base_state()[0][:, 0]
            speed_error += (vx - target).abs().masked_fill(~valid, 0)
            speed_samples += valid
        ticks += active
        passed |= reached
        fallen |= active & extras['fallen']
        active &= ~(reached | done)
        if not active.any().item():
            break
    return torch.stack((passed, fallen, active, ticks * env.control_dt, progress,
                        speed_error / speed_samples.clamp_min(1), speed_samples,
                        peak_pitch, peak_roll, peak_drift), dim=1).tolist()


def evaluate_courses(batch, terrain_seed, physics, surfaces=SURFACES):
    settings, run = batch.first_settings, batch.first_run
    task = settings['task']
    locomotion = task['locomotion']
    configure_eval_locomotion(locomotion, batch)
    if locomotion['terrain'] != 'scut_ground' or not locomotion['terrain_traversal']:
        raise ValueError('Use a SCUT ground checkpoint as the first checkpoint')
    locomotion.update(terrain_seed=terrain_seed, scut_ground_scale=1.0,
                      scut_ground_compound_fraction=0.10, scut_ground_single_side_fraction=0.10)
    locomotion['low_recovery']['flat_episode_fraction'] = 0.0
    if physics != 'checkpoint':
        task['domain_randomization']['enabled'] = physics == 'paired'
        # Gate measurements use the original full-width course at every checkpoint.
        locomotion['terrain_curriculum'].update(staged_bars=False, isolated_bars=False)
    cases = list(product(surfaces, (False, True), SPEEDS, HEIGHTS))
    trials = list(product(batch.paths, cases))
    courses = cases * len(batch.paths)
    env = AcceptanceEnv(TRAINING_DIR / run['model'], len(trials), episode_seconds=TIMEOUT_S + 1, task_config=task)
    if physics == 'paired':
        pair_dynamics(env, len(cases), len(batch.paths))
    policies = load_eval_policies(env, batch)
    with torch.inference_mode():
        env.begin_courses(courses)
        if physics == 'paired':
            pair_delays(env, len(cases), len(batch.paths))
        outcomes = drive(env, policies, courses)
    rows = []
    for number, ((checkpoint, (surface, reverse, speed, height)), values) in enumerate(zip(trials, outcomes, strict=True)):
        passed, fallen, timed_out, elapsed, progress, speed_mae, samples, pitch, roll, drift = values
        status = 'crossed' if passed else 'fall' if fallen else 'timeout' if timed_out else 'left_lane'
        rows.append(dict(checkpoint=str(checkpoint), surface=surface, reverse=reverse, speed_m_s=speed, height_m=height,
                         terrain_seed=terrain_seed, passed=bool(passed), status=status, elapsed_s=elapsed,
                         progress_m=progress, speed_mae_m_s=speed_mae if samples else None,
                         peak_abs_pitch_deg=pitch, peak_abs_roll_deg=roll, peak_drift_m=drift))
        if physics == 'paired':
            rows[-1]['domain_slot'] = number % len(cases)
    return rows


def compare(args):
    batch = load_eval_batch(args.checkpoints, require_same_model=True)
    rows = []
    for seed in args.terrain_seeds or (args.terrain_seed,):
        if args.physics == 'paired':
            torch.manual_seed(1000 + seed)
        gs.init(backend=gs.cuda, seed=123 + seed if args.physics == 'paired' else 123, logging_level='warning')
        try:
            rows.extend(evaluate_courses(batch, seed, args.physics, args.surfaces))
        finally:
            gs.destroy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for checkpoint in args.checkpoints:
        group = [row for row in rows if row['checkpoint'] == str(checkpoint)]
        print(f'{checkpoint}: {sum(row["passed"] for row in group)}/{len(group)} crossings', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', type=Path, nargs='+')
    parser.add_argument('--terrain-seed', type=int, default=271)
    parser.add_argument('--terrain-seeds', type=int, nargs='+', help='Evaluate each seed in a fresh scene')
    parser.add_argument('--physics', choices=('checkpoint', 'nominal', 'paired'), default='checkpoint')
    parser.add_argument('--surfaces', nargs='+', choices=SURFACES, default=SURFACES,
                        help='Screen selected surfaces before the complete gate')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    compare(args)


if __name__ == '__main__':
    main()
