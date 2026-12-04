"""Privileged RMA teacher and deployable history estimator."""

import torch
from torch import nn
from torch.func import functional_call
from torch.nn.functional import smooth_l1_loss
from rsl_rl.algorithms import PPO

from rl.parking_policy import ParkingActorCritic, ParkingPPO, ParkingRunner
from rl.support_tuning import RollHistoryTuning

LATENT_WIDTH = 4
TEACHER_LR_SCALE = 20.0
TEACHER_CONTEXT_LR_SCALE = 10.0
FINETUNE_CONTEXT_LR_SCALE = 2.0
ADAPTER_MIN_LR = 3e-4
TEACHER_AUX_LR = 1e-3
STUDENT_ADAPTER_UPDATES = 16
FINETUNE_ADAPTER_UPDATES = 8


class RmaActorCritic(ParkingActorCritic):
    def __init__(self, obs, obs_groups, num_actions, *, mode, history_steps, **kwargs):
        factors = obs["rma_factors"]
        super().__init__(obs, obs_groups, num_actions, actor_context=factors[:, :LATENT_WIDTH], **kwargs)
        self.mode = mode
        self.support_only_updates = False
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

    def act(self, obs, **kwargs):
        action = super().act(obs, **kwargs)
        if self.support_only_updates and torch.is_grad_enabled():
            weights = obs["support_active"].to(self.action_mean.dtype)
            self.action_mean.register_hook(lambda grad: grad * weights)
        return action

    def action_error_from_context(self, obs, predicted, target):
        with torch.no_grad():
            history_and_parking = super().get_actor_obs(obs)
            target_action = self.actor(self.actor_obs_normalizer(torch.cat((history_and_parking, target), dim=-1)))
        actor_params = {name: value.detach() for name, value in self.actor.named_parameters()}
        actor_input = self.actor_obs_normalizer(torch.cat((history_and_parking, predicted), dim=-1))
        predicted_action = functional_call(self.actor, actor_params, (actor_input,))
        return smooth_l1_loss(predicted_action, target_action, beta=0.2, reduction="none").mean(dim=-1)


class RmaPPO(ParkingPPO):
    def __init__(self, policy, *args, teacher_lr_scale=TEACHER_LR_SCALE,
                 teacher_context_lr_scale=TEACHER_CONTEXT_LR_SCALE, adapter_action_weight=0.0,
                 support_retention_weight=0.0, support_roll_seed=0.0, support_low_weight=1.0,
                 support_only_updates=False, support_tune_scope="roll_history", **kwargs):
        super().__init__(policy, *args, **kwargs)
        self.teacher_lr_scale = teacher_lr_scale
        self.teacher_context_lr_scale = teacher_context_lr_scale
        self.adapter_action_weight = adapter_action_weight if policy.mode == "finetune" else 0.0
        teacher_params = list(self.policy.rma_teacher.parameters())
        student_params = list(self.policy.rma_student.parameters())
        excluded = {id(p) for p in (*teacher_params, *student_params)}
        backbone_params = [p for p in self.policy.parameters() if id(p) not in excluded]
        self.optimizer = torch.optim.Adam([
            {"params": backbone_params, "lr": self.learning_rate},
            {"params": teacher_params, "lr": self._teacher_lr(self.learning_rate)},
        ])
        self.optimizer.register_step_pre_hook(self._restore_teacher_lr)
        self.adapter_optimizer = torch.optim.Adam(
            student_params, lr=max(self.learning_rate, ADAPTER_MIN_LR),
        )
        self._factor_decoder = None
        self._teacher_aux_optimizer = None
        self.support_tuning = None
        if support_retention_weight:
            self.support_tuning = RollHistoryTuning(policy, support_retention_weight, support_roll_seed,
                                                    support_low_weight, scope=support_tune_scope)
            self.optimizer.register_step_post_hook(self.support_tuning.project)
            policy.support_only_updates = support_only_updates

    def _teacher_lr(self, backbone_lr):
        return max(backbone_lr * self.teacher_lr_scale, ADAPTER_MIN_LR)

    def _restore_teacher_lr(self, optimizer, _args, _kwargs):
        # Upstream PPO writes the KL-adjusted backbone LR into every group before each step.
        backbone, teacher = optimizer.param_groups
        teacher["lr"] = self._teacher_lr(backbone["lr"])

    def _ensure_teacher_aux(self, factors_dim: int):
        if self._factor_decoder is None:
            self._factor_decoder = nn.Linear(LATENT_WIDTH, factors_dim).to(self.device)
            self._teacher_aux_optimizer = torch.optim.Adam(
                [*self.policy.rma_teacher.parameters(), *self._factor_decoder.parameters()],
                lr=TEACHER_AUX_LR,
            )

    def _sample_batch(self, observations):
        samples = observations.batch_size[0]
        indices = torch.randint(samples, (min(samples, 4096),), device=self.device)
        batch = observations[indices]
        if self.symmetry is not None:
            batch, _ = self.symmetry["data_augmentation_func"](obs=batch, actions=None, env=None)
        return batch

    def _update_teacher_representation(self, observations, updates=4):
        factors_all = observations["rma_factors"]
        self._ensure_teacher_aux(factors_all.shape[-1])
        factor_mean = factors_all.mean(dim=0, keepdim=True)
        recon_mae = factors_all.new_zeros(())
        latent_std = factors_all.new_zeros(())
        for _ in range(updates):
            batch = self._sample_batch(observations)
            target_factors = batch["rma_factors"] - factor_mean
            latent = self.policy.privileged_context(batch)
            pred_factors = self._factor_decoder(latent)
            loss = smooth_l1_loss(pred_factors, target_factors, beta=0.15) + 0.05 * latent.mean(dim=0).pow(2).mean()
            self._teacher_aux_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                [*self.policy.rma_teacher.parameters(), *self._factor_decoder.parameters()],
                self.max_grad_norm,
            )
            self._teacher_aux_optimizer.step()
            with torch.no_grad():
                recon_mae += (pred_factors - target_factors).abs().mean()
                latent_std += latent.std(dim=0).mean()
        return {
            "rma_factor_recon_mae": float(recon_mae / updates),
            "rma_latent_std": float(latent_std / updates),
        }

    def _train_adapter(self, observations, updates=4):
        error = observations["rma_factors"].new_zeros(())
        constant_error = torch.zeros_like(error)
        action_error = torch.zeros_like(error)
        action_count = None
        for _ in range(updates):
            batch = self._sample_batch(observations)
            with torch.no_grad():
                target = self.policy.privileged_context(batch)
            prediction = self.policy.adaptation(batch)
            loss = smooth_l1_loss(prediction, target, beta=0.15)
            if self.adapter_action_weight:
                groups = batch["rma_action_mask"]
                if action_count is None:
                    action_count = error.new_zeros(groups.shape[1])
                counts = groups.sum(dim=0)
                frame_error = self.policy.action_error_from_context(batch, prediction, target)
                by_group = (frame_error[:, None] * groups).sum(dim=0) / counts.clamp_min(1)
                alignment = by_group.sum() / (counts > 0).sum().clamp_min(1)
                loss = loss + self.adapter_action_weight * alignment
                action_error += alignment.detach()
                action_count += groups.float().mean(dim=0)
            self.adapter_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.rma_student.parameters(), self.max_grad_norm)
            self.adapter_optimizer.step()
            error += (prediction.detach() - target).abs().mean()
            constant_error += (target - target.median(dim=0).values).abs().mean()
        metrics = {
            "rma_latent_mae": float(error / updates),
            "rma_constant_latent_mae": float(constant_error / updates),
            "rma_adapter_lr": self.adapter_optimizer.param_groups[0]["lr"],
        }
        if self.adapter_action_weight and action_count is not None:
            metrics.update(rma_action_alignment=float(action_error / updates),
                           rma_action_turn_fraction=float(action_count[0] / updates),
                           rma_action_terrain_fraction=float(action_count[1] / updates))
            if action_count.numel() >= 3:
                metrics["rma_action_park_fraction"] = float(action_count[2] / updates)
        return metrics

    def update(self):
        observations = self.storage.observations.flatten(0, 1)
        if self.policy.mode == "student":
            # With the actor frozen, collect on the student's own estimated context.
            losses = {"value_function": 0.0, "surrogate": 0.0, "entropy": 0.0}
            self.storage.clear()
            losses.update(self._train_adapter(observations, updates=STUDENT_ADAPTER_UPDATES))
            return losses

        training_teacher = self.policy.mode == "teacher"
        ctx_weight = self.policy.actor[0].weight[:, -LATENT_WIDTH:]
        if training_teacher and not ctx_weight.count_nonzero():
            self._update_teacher_representation(observations, 16)
        ctx_scale = self.teacher_context_lr_scale if training_teacher else FINETUNE_CONTEXT_LR_SCALE
        if self.support_tuning is not None:
            ctx_scale = 1.0
        prev_ctx = ctx_weight.detach().clone() if ctx_scale != 1.0 else None
        losses = PPO.update(self)
        if prev_ctx is not None:
            with torch.no_grad():
                ctx_weight.copy_(prev_ctx + (ctx_weight - prev_ctx) * ctx_scale)
        if self.support_tuning is not None:
            retention = observations["policy"].new_zeros(())
            for _ in range(4):
                loss = self.support_tuning.retention_loss(self.policy, self._sample_batch(observations))
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_([self.support_tuning.first], self.max_grad_norm)
                self.optimizer.step()
                retention += loss.detach()
            losses.update(support_retention_loss=float(retention / 4),
                          rma_backbone_lr=self.optimizer.param_groups[0]["lr"])
            return losses
        losses.update(self._update_estimator(observations, 4))
        if training_teacher:
            losses.update(self._update_teacher_representation(observations, 4))
            losses["rma_teacher_lr"] = self.optimizer.param_groups[1]["lr"]
        losses["rma_backbone_lr"] = self.optimizer.param_groups[0]["lr"]
        losses.update(self._train_adapter(observations, updates=4 if training_teacher else FINETUNE_ADAPTER_UPDATES))
        return losses

    def training_state_dict(self):
        state = {"adapter_optimizer": self.adapter_optimizer.state_dict()}
        if self._factor_decoder is not None:
            state["factor_decoder"] = self._factor_decoder.state_dict()
            state["teacher_aux_optimizer"] = self._teacher_aux_optimizer.state_dict()
        if self.support_tuning is not None:
            state["support_reference"] = self.support_tuning.reference.state_dict()
        return state

    def load_training_state_dict(self, state):
        self.adapter_optimizer.load_state_dict(state["adapter_optimizer"])
        if self.support_tuning is not None:
            if "support_reference" not in state:
                raise ValueError("Use --init-checkpoint to start roll history tuning")
            self.support_tuning.reference.load_state_dict(state["support_reference"])
        if "factor_decoder" in state:
            self._ensure_teacher_aux(self.policy.rma_teacher[0].in_features)
            self._factor_decoder.load_state_dict(state["factor_decoder"])
            self._teacher_aux_optimizer.load_state_dict(state["teacher_aux_optimizer"])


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
        super().save(path, {**(infos or {}), "rma_mode": self.rma_mode,
                            "rma_training_state": self.alg.training_state_dict()})

    def load(self, path, load_optimizer=True, map_location=None):
        infos = super().load(path, load_optimizer=load_optimizer, map_location=map_location)
        if load_optimizer and infos and "rma_training_state" in infos:
            self.alg.load_training_state_dict(infos["rma_training_state"])
        return infos
