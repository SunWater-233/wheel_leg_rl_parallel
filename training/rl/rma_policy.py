"""Privileged RMA teacher and deployable history estimator."""

import torch
from torch import nn
from torch.nn.functional import smooth_l1_loss
from rsl_rl.algorithms import PPO

from rl.parking_policy import ParkingActorCritic, ParkingPPO, ParkingRunner

LATENT_WIDTH = 4


class RmaActorCritic(ParkingActorCritic):
    def __init__(self, obs, obs_groups, num_actions, *, mode, history_steps, **kwargs):
        factors = obs["rma_factors"]
        super().__init__(obs, obs_groups, num_actions, actor_context=factors[:, :LATENT_WIDTH], **kwargs)
        self.mode = mode
        self.history_width = obs["policy"].shape[-1] * history_steps
        self.rma_teacher = nn.Sequential(nn.Linear(factors.shape[-1], 32), nn.ELU(), nn.Linear(32, LATENT_WIDTH))
        self.rma_student = nn.Sequential(
            nn.Linear(self.history_width, 64), nn.ELU(), nn.Linear(64, 32), nn.ELU(), nn.Linear(32, LATENT_WIDTH),
        )

    def adaptation(self, obs):
        return torch.tanh(self.rma_student(obs["rma_history"][..., :self.history_width]))

    def privileged_context(self, obs):
        return torch.tanh(self.rma_teacher(obs["rma_factors"]))

    def get_actor_obs(self, obs):
        if self.mode == "teacher":
            latent = self.privileged_context(obs)
        else:
            with torch.no_grad():
                latent = self.adaptation(obs)
        return torch.cat((super().get_actor_obs(obs), latent), dim=-1)

    def update_normalization(self, obs):
        if self.mode != "student":
            super().update_normalization(obs)


class RmaPPO(ParkingPPO):
    def _train_adapter(self, observations, updates=4):
        error = observations["rma_factors"].new_zeros(())
        constant_error = torch.zeros_like(error)
        samples = observations.batch_size[0]
        for _ in range(updates):
            indices = torch.randint(samples, (min(samples, 4096),), device=self.device)
            batch = observations[indices]
            if self.symmetry is not None:
                batch, _ = self.symmetry["data_augmentation_func"](obs=batch, actions=None, env=None)
            with torch.no_grad():
                target = self.policy.privileged_context(batch)
            prediction = self.policy.adaptation(batch)
            loss = smooth_l1_loss(prediction, target, beta=0.15)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.rma_student.parameters(), self.max_grad_norm)
            self.optimizer.step()
            error += (prediction.detach() - target).abs().mean()
            constant_error += (target - target.median(dim=0).values).abs().mean()
        return {
            "rma_latent_mae": float(error / updates),
            "rma_constant_latent_mae": float(constant_error / updates),
        }

    def update(self):
        observations = self.storage.observations.flatten(0, 1)
        if self.policy.mode == "student":
            # With the actor frozen, collect on the student's own estimated context.
            losses = {"value_function": 0.0, "surrogate": 0.0, "entropy": 0.0}
            self.storage.clear()
        else:
            losses = PPO.update(self)
            losses.update(self._update_estimator(observations, 4))
        losses.update(self._train_adapter(observations))
        return losses


class RmaRunner(ParkingRunner):
    policy_class = RmaActorCritic
    algorithm_class = RmaPPO

    def __init__(self, env, *args, mode=None, history_steps=None, **kwargs):
        self.rma_mode = mode or env.rma_mode
        self.rma_history_steps = history_steps or env.rma_history_steps
        super().__init__(env, *args, **kwargs)

    def _make_policy(self, obs):
        return self.policy_class(
            obs, self.cfg["obs_groups"], self.env.num_actions,
            mode=self.rma_mode, history_steps=self.rma_history_steps, **self.policy_cfg,
        )

    def save(self, path, infos=None):
        super().save(path, {**(infos or {}), "rma_mode": self.rma_mode})
