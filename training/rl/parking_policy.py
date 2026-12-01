"""Supervised longitudinal estimates used by the locomotion actor."""

import torch
from torch import nn
from torch.nn.functional import smooth_l1_loss
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic, resolve_rnd_config, resolve_symmetry_config

from parking_reference import CONTEXT_WIDTH, DISPLACEMENT_SCALE, ESTIMATE_WIDTH, SPEED_SCALE
from rl.runner import RobotRunner


class ParkingActorCritic(ActorCritic):
    def __init__(self, obs, obs_groups, num_actions, *, actor_context=None, **kwargs):
        context = obs["parking_context"]
        dimensions = obs.copy()
        dimensions["parking_estimates"] = context[:, :ESTIMATE_WIDTH]
        groups = {**obs_groups, "policy": [*obs_groups["policy"], "parking_estimates"]}
        if actor_context is not None:
            dimensions["actor_context"] = actor_context
            groups["policy"].append("actor_context")
        super().__init__(dimensions, groups, num_actions, **kwargs)
        history_width = sum(obs[key].shape[-1] for key in obs_groups["policy"])
        self.velocity_encoder = nn.Sequential(nn.Linear(history_width, 64), nn.ELU(), nn.Linear(64, 1))
        self.position_encoder = nn.Sequential(nn.Linear(CONTEXT_WIDTH - 1, 32), nn.ELU(), nn.Linear(32, 1))

    def sensor_history(self, obs):
        return torch.cat((obs["policy"], obs["policy_history"]), dim=-1)

    def longitudinal_estimates(self, history, context):
        velocity = self.velocity_encoder(history).clamp(-6.0, 6.0)
        position = self.position_encoder(context[..., :-1]).clamp(-3.5, 3.5)
        return velocity, position

    def get_actor_obs(self, obs):
        history = self.sensor_history(obs)
        context = obs["parking_context"]
        valid = context[..., -1:]
        with torch.no_grad():
            velocity, position = self.longitudinal_estimates(history, context)
        return torch.cat((history, velocity, position * valid, valid), dim=-1)


class ParkingPPO(PPO):
    def _update_estimator(self, observations, updates):
        samples = observations.batch_size[0]
        velocity_mae = observations["parking_target"].new_zeros(())
        position_mae = torch.zeros_like(velocity_mae)
        valid_batches = torch.zeros_like(velocity_mae)
        for _ in range(updates):
            indices = torch.randint(samples, (min(samples, 4096),), device=self.device)
            batch = observations[indices]
            if self.symmetry is not None and self.symmetry.get("data_augmentation_func") is not None:
                batch, _ = self.symmetry["data_augmentation_func"](obs=batch, actions=None, env=None)
            target = batch["parking_target"]
            context = batch["parking_context"]
            velocity, position = self.policy.longitudinal_estimates(self.policy.sensor_history(batch), context)
            speed_target = target[:, :1].clamp(-3.0, 3.0) / SPEED_SCALE
            distance_target = target[:, 1:2].clamp(-0.35, 0.35) / DISPLACEMENT_SCALE
            near_stop = target[:, :1].abs() < 0.15
            speed_weight = 1.0 + 3.0 * near_stop
            position_valid = target[:, 2:3]
            valid_count = position_valid.sum()
            velocity_loss = smooth_l1_loss(velocity, speed_target, beta=0.15, reduction="none")
            position_loss = smooth_l1_loss(position, distance_target, beta=0.15, reduction="none")
            loss = (speed_weight * velocity_loss).mean() + (position_valid * position_loss).sum() / valid_count.clamp_min(1)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            with torch.no_grad():
                velocity_mae += ((velocity - speed_target).abs() * near_stop).sum() / near_stop.sum().clamp_min(1)
                position_mae += ((position - distance_target).abs() * position_valid).sum() / valid_count.clamp_min(1)
                valid_batches += valid_count > 0
        return {
            "parking_near_zero_speed_mae_m_s": float(velocity_mae * SPEED_SCALE / updates),
            "parking_position_mae_m": float(position_mae * DISPLACEMENT_SCALE / valid_batches.clamp_min(1)),
            "parking_position_valid_batch_fraction": float(valid_batches / updates),
        }

    def update(self):
        observations = self.storage.observations.flatten(0, 1)
        # A warm-started actor initially has zero weights on the three added inputs.
        if not self.optimizer.state and not self.policy.actor[0].weight[:, -ESTIMATE_WIDTH:].count_nonzero():
            self._update_estimator(observations, 16)
        losses = super().update()
        losses.update(self._update_estimator(observations, 4))
        return losses


class ParkingRunner(RobotRunner):
    policy_class = ParkingActorCritic
    algorithm_class = ParkingPPO

    def _make_policy(self, obs):
        return self.policy_class(obs, self.cfg["obs_groups"], self.env.num_actions, **self.policy_cfg)

    def _construct_algorithm(self, obs):
        self.alg_cfg = resolve_rnd_config(self.alg_cfg, obs, self.cfg["obs_groups"], self.env)
        self.alg_cfg = resolve_symmetry_config(self.alg_cfg, self.env)
        self.policy_cfg.pop("class_name")
        self.alg_cfg.pop("class_name")
        policy = self._make_policy(obs)
        algorithm = self.algorithm_class(policy, device=self.device, **self.alg_cfg, multi_gpu_cfg=self.multi_gpu_cfg)
        algorithm.init_storage("rl", self.env.num_envs, self.num_steps_per_env, obs, [self.env.num_actions])
        return algorithm
