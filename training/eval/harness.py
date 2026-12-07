"""Shared multi-checkpoint loading and policy-building helpers for acceptance suites."""

from pathlib import Path

from rl.checkpoint import CheckpointBatch, build_inference_policy, load_checkpoint_snapshots


def load_eval_batch(checkpoints, *, require_same_model=False) -> CheckpointBatch:
    """Load and validate run_config snapshots for one or more evaluation checkpoints."""
    return load_checkpoint_snapshots(checkpoints, require_same_model=require_same_model)


def configure_eval_locomotion(locomotion: dict, batch: CheckpointBatch) -> None:
    """Align shared locomotion observation settings across a batch of checkpoints."""
    locomotion["actor_true_forward_speed"] = batch.any_speed_input
    locomotion["actor_history_steps"] = batch.max_history_steps
    locomotion["learned_parking"] = any(cfg["task"]["locomotion"]["learned_parking"] for cfg, _ in batch.snapshots)
    rma_settings = [cfg["task"]["locomotion"] for cfg, _ in batch.snapshots
                    if cfg["task"]["locomotion"]["rma_mode"] != "off"]
    if rma_settings:
        locomotion["rma_mode"] = "student"
        locomotion["rma_history_steps"] = max(cfg["rma_history_steps"] for cfg in rma_settings)
    leg_scales = {float(cfg["task"]["locomotion"].get("leg_action_scale", 0.0)) for cfg, _ in batch.snapshots}
    leg_limits = {float(cfg["task"]["locomotion"].get("leg_offset_limit", 0.35)) for cfg, _ in batch.snapshots}
    if len(leg_scales) == 1:
        locomotion["leg_action_scale"] = next(iter(leg_scales))
    if len(leg_limits) == 1:
        locomotion["leg_offset_limit"] = next(iter(leg_limits))


def load_eval_policies(env, batch: CheckpointBatch, *, ppo_override: dict | None = None):
    """Build deterministic inference policies for every checkpoint in `batch`."""
    policies = []
    for path, (cfg, _), use_speed, steps in zip(
        batch.paths, batch.snapshots, batch.speed_inputs, batch.history_steps, strict=True
    ):
        ppo = cfg["ppo"] if ppo_override is None else ppo_override
        locomotion = cfg["task"]["locomotion"]
        policies.append(
            build_inference_policy(
                env,
                ppo,
                path,
                actor_true_forward_speed=use_speed,
                actor_history_steps=steps,
                learned_parking=locomotion["learned_parking"],
                rma_mode=locomotion["rma_mode"],
                rma_history_steps=locomotion["rma_history_steps"],
            )
        )
    return policies


def load_single_policy(env, ppo: dict, checkpoint: Path, *, actor_true_forward_speed=False, actor_history_steps=1):
    """Build a single deterministic inference policy for an evaluation environment."""
    return build_inference_policy(
        env,
        ppo,
        checkpoint,
        actor_true_forward_speed=actor_true_forward_speed,
        actor_history_steps=actor_history_steps,
    )
