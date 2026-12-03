"""Fit a scratch RMA actor to successful reference trajectories with policy retention."""

import argparse
from contextlib import ExitStack
from itertools import cycle, islice, product
import json
from pathlib import Path
from time import monotonic

import genesis as gs
import torch
from torch.nn import functional as F

from configs.schema import SNAPSHOT_NAME, TRAINING_DIR
from eval.complex_terrain import AcceptanceEnv, COURSE_END_X, TIMEOUT_S
from eval.harness import configure_eval_locomotion, load_eval_batch, load_eval_policies
from rl.evaluator import attach_local_view
from viz.live_view import TrainingView


REPLAY_ROWS_PER_GROUP = 1024
YAW_REPLAY_RATES = (-2.95, -2.65, -2.15, -1.90, -1.30, -1.10, -0.85,
                    0.85, 1.10, 1.30, 1.90, 2.15, 2.65, 2.95)
YAW_REPLAY_HEIGHTS = (0.185, 0.195, 0.215, 0.235)
BAR_RETENTION_FOCUSES = ("balance", "yaw", "stairs", "bars_high", "robust")
BAR_EXPERT_FOCUSES = ("bars", "bars_high")


def cases_for_replay(focus, num_envs):
    if focus == "yaw":
        expert = list(product(("flat",), (False,), (0.0,), YAW_REPLAY_HEIGHTS)) * (len(YAW_REPLAY_RATES) * 6)
    elif focus == "stairs":
        ordinary = list(product(("stairs",), (False, True), (0.60, 0.64, 0.68, 0.72), (0.175, 0.18, 0.19, 0.205)))
        inverse = [("inv_stairs_high", *case[1:]) for case in ordinary]
        expert = (ordinary * 3 + inverse) * 3
    elif focus == "bars_high":
        expert = list(product(("bars",), (False,), (0.74, 0.78, 0.82, 0.86, 0.90),
                              (0.218, 0.230, 0.246, 0.258))) * 18
    elif focus == "robust":
        side_bars = list(product(("single_side_bars_left", "single_side_bars_right"), (False, True),
                                 (0.59, 0.63, 0.69, 0.77, 0.85), (0.175, 0.19, 0.22, 0.25))) * 3
        slopes = list(product(("rough_slope",), (False, True), (0.62, 0.69, 0.77, 0.85),
                              (0.18, 0.20, 0.23, 0.25))) * 7
        stairs = list(product(("stairs",), (False, True), (0.62, 0.67, 0.73), (0.18, 0.19, 0.23))) * 6
        expert = side_bars + slopes + stairs
    elif focus == "balance":
        stairs = list(product(("stairs", "inv_stairs_high"), (False, True),
                              (0.61, 0.68, 0.74), (0.18, 0.19, 0.225))) * 5
        slope = list(product(("rough_slope",), (True,), (0.62, 0.71, 0.79, 0.86),
                              (0.18, 0.195, 0.225, 0.245))) * 12
        expert = stairs + slope
    else:
        expert_terrains = ("bars",) if focus == "bars" else ("bars", "stairs", "inv_stairs_high")
        repetitions = 12 if focus == "bars" else 4
        expert = list(product(expert_terrains, (False, True),
                              (0.61, 0.70, 0.78, 0.86), (0.18, 0.195, 0.225, 0.245))) * repetitions
    if focus in ("yaw", "bars_high", "robust"):
        retention = ("bars", "stairs", "inv_stairs_high")
    else:
        retention = ("stairs", "inv_stairs_high") if focus == "bars" else ("bars",)
    terrain = list(product(("rough_slope", "rough", "staggered_bars", *retention), (False, True),
                           (0.58, 0.75, 0.88), (0.18, 0.24))) * 2
    if focus in BAR_RETENTION_FOCUSES:
        terrain += list(product(("bars",), (False, True), (0.65, 0.80, 0.86), (0.18, 0.24))) * 8
    flat = list(product(("flat",), (False, True), (0.0, 0.32, 0.80, 1.30), (0.18, 0.24))) * 4
    retention = terrain + flat
    expert_count = min(num_envs - 1, max(1, round(num_envs * len(expert) / (len(expert) + len(retention)))))

    def expand(cases, count):
        if count >= len(cases):
            return list(islice(cycle(cases), count))
        return [cases[i * len(cases) // count] for i in range(count)]

    return expand(expert, expert_count), expand(retention, num_envs - expert_count)


def replay_sample(ids):
    if ids.numel() <= REPLAY_ROWS_PER_GROUP:
        return ids
    selected = torch.randperm(ids.numel(), device=ids.device)[:REPLAY_ROWS_PER_GROUP]
    return ids[selected]


@torch.no_grad()
def collect(env, expert_policy, own_policy, expert_cases, own_cases, focus, *, view=None):
    cases = expert_cases + own_cases
    expert_count = len(expert_cases)
    env.begin_courses(cases)
    if focus in ("stairs", "robust"):
        # Randomize delays within configured training bounds for the first attempt only.
        env.auto_commands = True
        try:
            env._reset_delay_buffers(env.all_envs)
        finally:
            env.auto_commands = False
    actor = own_policy.__self__
    direction = env.commands.new_tensor([-1.0 if reverse else 1.0 for _, reverse, _, _ in cases])
    flat_ids = env.all_envs[env.surface == 0]
    if focus == "yaw":
        flat_ids = flat_ids[flat_ids >= expert_count]
        yaw_targets = env.commands.new_tensor(YAW_REPLAY_RATES)
        assignment = torch.arange(expert_count, device=env.device) // len(YAW_REPLAY_HEIGHTS)
        expert_yaw = yaw_targets[assignment % yaw_targets.numel()]
    straight = env.goals[:, 0].clone()
    yaw = env.commands.new_tensor((-2.8, -2.0, -1.2, 0.0, 0.0, 1.2, 2.0, 2.8))
    active = torch.ones_like(direction, dtype=torch.bool)
    crossed = torch.zeros_like(active)
    expert_rows, own_rows = [], []
    outer = env.lanes.outer_bar_x
    bar_centers = env.commands.new_tensor((-outer, -outer / 3, outer / 3, outer))
    protected_bars = env.surface == env.lanes.surfaces.index("bars")
    if focus == "bars_high":
        target_bars = torch.tensor(
            [surface == "bars" and not reverse and height >= 0.21 for surface, reverse, _, height in own_cases],
            dtype=torch.bool, device=env.device,
        )
    if focus == "robust":
        stair_surface = env.lanes.surfaces.index("stairs")
        low_stairs = (env.surface == stair_surface) & (env.goals[:, 2] <= 0.195)
        lateral_start = env.robot.get_pos()[:expert_count, 1].clone()
        lateral_peak = torch.zeros_like(lateral_start)
    mix_expert = focus in BAR_EXPERT_FOCUSES or focus == "robust"
    if mix_expert:
        rollin_weights = env.commands.new_tensor((0.0, 0.10, 0.20, 0.35))
        expert_ids = env.all_envs[:expert_count]
        # Repeated cases receive independent dynamics and four proportions of scratch control.
        if focus == "robust":
            weight_index = torch.randint(len(rollin_weights), (expert_count,), device=env.device)
        else:
            weight_index = (expert_ids // len(set(expert_cases))) % len(rollin_weights)
        rollout_weight = rollin_weights[weight_index]
    horizon = round(TIMEOUT_S / env.control_dt)
    started = monotonic()
    for step in range(horizon):
        if step == round(2.0 / env.control_dt):
            env.goals[flat_ids, 0] = 0
        if step == round(7.0 / env.control_dt):
            env.goals[flat_ids, 0] = straight[flat_ids] * 0.35
            rates = yaw[(torch.arange(flat_ids.numel(), device=env.device) // 2) % yaw.numel()]
            if focus == "yaw":
                rates = rates.masked_fill(straight[flat_ids] == 0, 0)
            env.goals[flat_ids, 1] = rates
        if step == round(12.0 / env.control_dt):
            env.goals[flat_ids, :2] = 0
        if focus == "yaw":
            env.goals[:expert_count, 1] = min(1.0, step * env.control_dt / 1.5) * expert_yaw
        velocity, angular, _, _ = env._base_state()
        env._advance_commands(velocity, angular)
        obs = env.get_observations()
        x = direction * env.robot.get_pos()[:, 0]
        expert_action = expert_policy(obs[:expert_count])
        executed = expert_action
        if mix_expert:
            # Mix actions during collection only. Preserve the expert action as the training target.
            executed = expert_action.lerp(own_policy(obs[:expert_count]), rollout_weight[:, None])
        actions = torch.cat((executed, own_policy(obs[expert_count:])))
        if step % 2 == 0:
            features = actor.actor_obs_normalizer(actor.get_actor_obs(obs))
            expert_window = x[:expert_count].abs() <= 3.05
            if focus in BAR_EXPERT_FOCUSES:
                expert_window = (x[:expert_count, None] - bar_centers).abs().amin(dim=1) <= 0.52
            ids = replay_sample((active[:expert_count] & expert_window).nonzero(as_tuple=True)[0])
            expert_rows.append((ids, features[ids], expert_action[ids]))
            keep_own = active[expert_count:]
            if focus == "bars_high":
                near_bar = (x[expert_count:, None] - bar_centers).abs().amin(dim=1) <= 0.52
                # The expert supervises these contacts. Retain the old actions on other courses and approaches.
                keep_own = keep_own & ~(target_bars & near_bar)
            ids = replay_sample(keep_own.nonzero(as_tuple=True)[0]) + expert_count
            weight = torch.ones_like(x[ids])
            if focus in BAR_RETENTION_FOCUSES:
                near = (x[ids, None] - bar_centers).abs().amin(dim=1) <= 0.52
                weight += 7 * (protected_bars[ids] & near)
            if focus == "robust":
                weight += 3 * (low_stairs[ids] & (x[ids].abs() <= 3.05))
            own_rows.append((features[ids], actions[ids], weight))
        _, _, done, _ = env.step(actions)
        pos = env.robot.get_pos()
        reached = active & ~done & (env.surface != 0) & (direction * pos[:, 0] >= COURSE_END_X)
        if focus == "robust":
            lateral = (pos[:expert_count, 1] - lateral_start).abs()
            valid = (active & ~done)[:expert_count]
            torch.maximum(lateral_peak, lateral.masked_fill(~valid, 0), out=lateral_peak)
        crossed |= reached
        active &= ~(done | reached)
        if (step + 1) % 100 == 0 or step + 1 == horizon:
            elapsed = monotonic() - started
            steps = env.num_envs * (step + 1)
            throughput = steps / elapsed
            print(f"replay={step + 1}/{horizon} envs={env.num_envs} env_steps_per_s={throughput:.0f}", flush=True)
            if view is not None:
                view.add_metrics(iteration=0, steps=steps, steps_per_second=throughput, elapsed=elapsed,
                                 reward=None, episode_length=None, value_loss=None, policy_loss=None)
    if focus == "yaw":
        crossed[:expert_count] = active[:expert_count]
    ids, features, targets = (torch.cat(field) for field in zip(*expert_rows, strict=True))
    keep = crossed[ids]
    examples = {}
    success_by_trial = crossed[:expert_count].tolist()
    yaw_by_trial = expert_yaw.tolist() if focus == "yaw" else None
    for j, ((name, reverse, _, _), success) in enumerate(zip(expert_cases, success_by_trial, strict=True)):
        if focus == "yaw":
            key = "flat/negative_spin" if yaw_by_trial[j] < 0 else "flat/positive_spin"
        else:
            key = f"{name}/{'reverse' if reverse else 'forward'}"
        examples[key] = examples.get(key, 0) + int(success)
    print(f"Successful expert episodes {examples}", flush=True)
    surfaces = {name for name, *_ in expert_cases}
    if not all(sum(n for case, n in examples.items() if case.startswith(name)) for name in surfaces):
        raise RuntimeError("Missing successful demonstrations for one or more expert surfaces")
    quality = 1.0 / (1.0 + lateral_peak / 0.30) if focus == "robust" else features.new_ones(expert_count)
    return (features[keep], targets[keep], ids[keep], quality), tuple(
        torch.cat(field) for field in zip(*own_rows, strict=True)
    )


def fit(args):
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    batch = load_eval_batch((args.reference, args.initial), require_same_model=True)
    settings, run = batch.first_settings, batch.first_run
    task = settings["task"]
    locomotion = task["locomotion"]
    configure_eval_locomotion(locomotion, batch)
    locomotion["low_recovery"]["flat_episode_fraction"] = 0.0
    locomotion.update(terrain_seed=args.seed, scut_ground_compound_fraction=0.10, scut_ground_single_side_fraction=0.10)
    if args.focus == "yaw":
        from eval.yaw_stability import set_timing_profile

        set_timing_profile(locomotion, "hw20ms")
    task["domain_randomization"].update(enabled=True, nominal_probability=0.10 if args.focus == "robust" else 0.30)
    expert_cases, own_cases = cases_for_replay(args.focus, args.num_envs)
    count = len(expert_cases) + len(own_cases)
    with ExitStack() as stack:
        use_viewer = args.live_port is not None and not args.no_viewer
        view = None if args.live_port is None else stack.enter_context(
            TrainingView(args.live_port, iterations=args.updates, robot="Wheel Leg V0.2", num_envs=count, fps=8, stream=False)
        )
        gs.init(backend=gs.cuda, seed=args.seed, logging_level="warning")
        stack.callback(gs.destroy)
        env = AcceptanceEnv(TRAINING_DIR / run["model"], count, episode_seconds=TIMEOUT_S + 1,
                            task_config=task, viewer=use_viewer, training_view_fps=8 if use_viewer else None)
        expert_policy, own_policy = load_eval_policies(env, batch)
        if view is not None:
            camera = None
            if use_viewer:
                from viz.viewer_drive import ViewerFollow

                camera = env.scene.viewer.add_plugin(ViewerFollow())
            attach_local_view(env, view, camera, 8)
        expert, retention = collect(env, expert_policy, own_policy, expert_cases, own_cases, args.focus, view=view)
        actor = own_policy.__self__.actor
        if actor(expert[0][:1]).shape != (1, env.num_actions):
            raise ValueError("Action imitation requires a deterministic diagonal-Gaussian mean actor")
        x, y, trial, quality = expert
        x0, y0, retention_weights = retention
        sizes = torch.bincount(trial, minlength=len(expert_cases)).clamp_min(1)
        # Give each successful traversal the same total weight regardless of its speed.
        weights = quality[trial] / sizes[trial]
        optimizer = torch.optim.Adam(actor.parameters(), lr=args.learning_rate)
        checkpoint = torch.load(args.initial, map_location="cpu", weights_only=True)
        checkpoint["optimizer_state_dict"]["state"] = {}
        checkpoint["infos"].pop("rma_training_state", None)
        checkpoint["infos"]["rma_action_imitation_reference"] = str(args.reference.resolve())
        snapshot = json.loads(args.initial.with_name(SNAPSHOT_NAME).read_text(encoding="utf-8"))
        snapshot["run"].update(init_checkpoint=str(args.initial.resolve()), imitation_reference=str(args.reference.resolve()),
                               imitation_focus=args.focus, imitation_learning_rate=args.learning_rate,
                               imitation_retention_weight=args.retention_weight,
                               seed=args.seed, iterations=args.updates, num_envs=count)
        (args.output / SNAPSHOT_NAME).write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Fitting {len(x)} successful expert samples and {len(x0)} retention samples", flush=True)
        started = monotonic()
        simulated_steps = env.num_envs * round(TIMEOUT_S / env.control_dt)
        for step in range(1, args.updates + 1):
            i = torch.multinomial(weights, 512, replacement=True)
            j = (torch.multinomial(retention_weights, 1024, replacement=True) if args.focus in BAR_RETENTION_FOCUSES
                 else torch.randint(len(x0), (1024,), device=x0.device))
            guide = F.smooth_l1_loss(actor(x[i]), y[i], beta=0.2)
            preserve = F.mse_loss(actor(x0[j]), y0[j])
            optimizer.zero_grad(set_to_none=True)
            (guide + args.retention_weight * preserve).backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            optimizer.step()
            if step % 20 == 0 or step == args.updates:
                print(f"update={step} expert_loss={guide.item():.5f} retention_mse={preserve.item():.6f}", flush=True)
            if view is not None and (step % 5 == 0 or step == args.updates):
                view.add_metrics(iteration=step, steps=simulated_steps, steps_per_second=None,
                                 elapsed=monotonic() - started, reward=None, episode_length=None,
                                 value_loss=None, policy_loss=guide.item())
            if step in args.save or step == args.updates:
                checkpoint["iter"] = step
                checkpoint["model_state_dict"].update(
                    {f"actor.{key}": value.detach().cpu() for key, value in actor.state_dict().items()}
                )
                torch.save(checkpoint, args.output / f"model_{step}.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=601)
    parser.add_argument("--num-envs", type=int, default=4096, help="Parallel environments for collecting replay")
    parser.add_argument("--focus", choices=("mixed", "bars", "bars_high", "balance", "yaw", "stairs", "robust"),
                        default="mixed")
    parser.add_argument("--updates", type=int, default=240)
    parser.add_argument("--save", type=int, nargs="+", default=(20, 60, 120))
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--retention-weight", type=float, default=5.0)
    parser.add_argument("--live-port", type=int)
    parser.add_argument("--no-viewer", action="store_true", help="Serve the live web dashboard without opening a Genesis window")
    args = parser.parse_args()
    if args.num_envs < 2:
        parser.error("--num-envs needs one expert environment and one retention environment")
    if args.updates < 1 or args.learning_rate <= 0 or args.retention_weight < 0:
        parser.error("Updates and learning rate must be positive, and retention weight must be nonnegative")
    fit(args)


if __name__ == "__main__":
    main()
