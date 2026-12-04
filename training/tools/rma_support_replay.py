"""Fit roll-history feedback against measured rebound work with nominal action retention."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from configs.schema import SNAPSHOT_NAME, load_snapshot
from rl.support_tuning import RollHistoryTuning


def actor_from_checkpoint(weights, dimensions):
    layers = []
    for index, (inputs, outputs) in enumerate(zip(dimensions, dimensions[1:])):
        if index:
            layers.append(nn.ELU())
        layers.append(nn.Linear(inputs, outputs))
    actor = nn.Sequential(*layers)
    actor.load_state_dict({name[len("actor."):]: value for name, value in weights.items()
                          if name.startswith("actor.")})
    return actor


def fit(args):
    torch.manual_seed(args.seed)
    config, _ = load_snapshot(args.reference.with_name(SNAPSHOT_NAME))
    specification = config["ppo"]["policy"]
    if specification["activation"] != "elu":
        raise ValueError("Replay tuning requires the V0.2 ELU actor")
    checkpoint = torch.load(args.reference, weights_only=False, map_location="cpu")
    weights = checkpoint["model_state_dict"]
    actor = actor_from_checkpoint(weights, [147, *specification["actor_hidden_dims"], 6]).to(args.device)
    policy = SimpleNamespace(actor=actor, mode="finetune", actor_obs_normalization=False,
                             velocity_encoder=[SimpleNamespace(in_features=140)])
    guard = RollHistoryTuning(policy, args.retention, seed_strength=0.0, scope=args.scope)
    guard.initialize()
    checkpoint.setdefault("infos", {})["support_reference_actor"] = {
        name: value.detach().cpu() for name, value in guard.reference.state_dict().items()
    }
    with np.load(args.samples, allow_pickle=False) as data:
        event = torch.from_numpy(data["observed"]).to(args.device)
        work = torch.from_numpy(data["work"]).to(args.device)
        guard_window = torch.from_numpy(data["early"]).to(args.device)
        protected = torch.from_numpy(data["protected"]).to(args.device)
        holdout = torch.from_numpy(data["holdout"]).to(args.device)
    if not holdout.any() or holdout.all():
        raise ValueError("Replay must contain fitting and holdout events")
    if event.ndim != 3 or event.shape[-1] != 147 or protected.ndim != 2 or protected.shape[-1] != 147:
        raise ValueError("Unexpected V0.2 replay feature dimensions")

    offset_limit = 0.35 / 0.2

    def rebound_power(action, gain):
        return torch.einsum("etj,edtj->ed", action[..., :4].clamp(-offset_limit, offset_limit), gain)

    with torch.no_grad():
        anchor = actor(event)
        clean_anchor = actor(protected)
        reference_work = rebound_power(anchor, work)
    held, held_work = event[holdout], work[holdout]
    event, work, early, train_ref, train_power = (
        value[~holdout] for value in (event, work, guard_window, anchor, reference_work)
    )
    optimizer = torch.optim.Adam([guard.first], lr=args.learning_rate)
    optimizer.register_step_post_hook(guard.project)
    args.output.mkdir(parents=True, exist_ok=False)
    snapshot = json.loads(args.reference.with_name(SNAPSHOT_NAME).read_text(encoding="utf-8"))
    snapshot["run"].update(init_checkpoint=str(args.reference.resolve()), support_replay=True,
                           support_replay_retention=args.retention, support_replay_target=args.target,
                           seed=args.seed, iterations=args.updates)
    (args.output / SNAPSHOT_NAME).write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")

    for step in range(1, args.updates + 1):
        ids = torch.randint(len(protected), (args.batch,), device=args.device)
        action = actor(event)
        difference = action - train_ref
        reduced_work = train_power - args.target * train_power.abs()
        excess = (rebound_power(action, work) - reduced_work).clamp_min(0.0) / 8.0
        # Constrain the original correction at impact and preserve the slower recovery trajectory.
        slow = nn.functional.avg_pool1d(difference.transpose(1, 2), kernel_size=7, stride=1)
        ordinary_error = (actor(protected[ids]) - clean_anchor[ids]).square().mean()
        early_error = (difference.square().mean(dim=2) * early).sum() / early.sum()
        wheel_error = difference[..., 4:].square().mean()
        loss = (excess.square().mean() + args.retention * ordinary_error + 25.0 * early_error
                + 20.0 * slow.square().mean() + 6.0 * wheel_error + 1.5 * difference.square().mean())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % args.save_interval == 0 or step == args.updates:
            with torch.no_grad():
                aligned = rebound_power(actor(held), held_work)
                validation_work = reference_work[holdout]
                print(f"update {step} | held-out work {validation_work.median().item():.3f} -> "
                      f"{aligned.median().item():.3f} W | ordinary action RMS "
                      f"{ordinary_error.sqrt().item():.4f}", flush=True)
                weights.update({f"actor.{name}": value.detach().cpu() for name, value in actor.state_dict().items()})
                torch.save(checkpoint, args.output / f"model_{step}.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--updates", type=int, default=120)
    parser.add_argument("--save-interval", type=int, default=40)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=4e-4)
    parser.add_argument("--retention", type=float, default=30.0)
    parser.add_argument("--target", type=float, default=0.25)
    parser.add_argument("--scope", choices=("roll_history", "leg_feedback"), default="roll_history")
    parser.add_argument("--seed", type=int, default=745)
    args = parser.parse_args()
    if min(args.updates, args.save_interval, args.batch) < 1 or not 0.0 < args.target < 1.0:
        parser.error("Positive counts and a fractional rebound work target are required")
    fit(args)


if __name__ == "__main__":
    main()
