"""Tune roll-rate history feedback while retaining the reference locomotion policy."""

from copy import deepcopy
from math import pi

import torch


ROLL_FEATURE_INDICES = (4,)
LEG_FEEDBACK_FEATURE_INDICES = (4, 8, 10, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22, 23, 26, 27)
SUPPORT_TUNE_SCOPES = {
    "roll_history": ROLL_FEATURE_INDICES,
    "leg_feedback": LEG_FEEDBACK_FEATURE_INDICES,
}


class RollHistoryTuning:
    def __init__(self, policy, retention_weight, seed_strength, low_weight=1.0, scope="roll_history"):
        if policy.mode != "finetune" or policy.actor_obs_normalization:
            raise ValueError("Roll history tuning requires the unnormalized V0.2 finetune actor")
        if scope not in SUPPORT_TUNE_SCOPES:
            raise ValueError(f"Unsupported support_tune_scope: {scope!r}")
        width = policy.velocity_encoder[0].in_features
        if width != 5 * 28:
            raise ValueError("Roll history tuning requires five V0.2 observation frames")
        self.actor = policy.actor
        self.reference = deepcopy(self.actor).eval().requires_grad_(False)
        self.weight = retention_weight
        self.seed_strength = seed_strength
        self.low_weight = low_weight
        self.scope = scope
        self.first = self.actor[0].weight
        self.roll_columns = torch.arange(4, width, 28, device=self.first.device)
        indices = sorted(frame * 28 + offset for frame in range(5) for offset in SUPPORT_TUNE_SCOPES[scope])
        self.columns = torch.tensor(indices, device=self.first.device, dtype=torch.long)
        self.actor.requires_grad_(False)
        self.first.requires_grad_(True)
        mask = torch.zeros_like(self.first)
        mask[:, self.columns] = 1.0
        self.first.register_hook(lambda grad: grad * mask)

    @torch.no_grad()
    def initialize(self, reference_state=None):
        state = self.actor.state_dict() if reference_state is None else reference_state
        self.reference.load_state_dict(state)
        if not self.seed_strength:
            return
        ref = self.first[:, self.roll_columns].T.double()
        lags = torch.arange(len(self.roll_columns), device=ref.device, dtype=ref.dtype)

        def basis(frequencies):
            phase = -2 * pi * ref.new_tensor(frequencies)[:, None] * lags * 0.02
            return torch.cat((phase.cos(), phase.sin()))

        low = self.low_weight * basis((0.7, 1.5, 2.5, 3.5))
        middle = basis(tuple(range(8, 17)))
        identity = torch.eye(len(lags), device=ref.device, dtype=ref.dtype) * 0.5
        dc = ref.new_full((1, len(lags)), 10.0)
        design = torch.cat((identity, low, middle, dc))
        target = torch.cat((identity, low, (1.0 - self.seed_strength) * middle, dc)) @ ref
        seeded = torch.linalg.solve(design.T @ design, design.T @ target)
        self.first[:, self.roll_columns] = seeded.T.to(self.first.dtype)
        self.project()

    @torch.no_grad()
    def project(self, *_):
        # Equal values across the roll-rate history retain the same contribution to the actor.
        taps = self.first[:, self.roll_columns]
        initial = self.reference[0].weight[:, self.roll_columns]
        self.first[:, self.roll_columns] = taps - (taps - initial).mean(dim=1, keepdim=True)

    def retention_loss(self, policy, batch):
        with torch.no_grad():
            features = policy.get_actor_obs(batch)
            target = self.reference(features)
            keep = batch["support_active"][:, 0].logical_not().to(features.dtype)
            keep = keep * (1.0 + batch["rma_action_mask"].any(dim=1))
        mse = (self.actor(features) - target).square().mean(dim=1)
        return self.weight * (mse * keep).sum() / keep.sum().clamp_min(1)
