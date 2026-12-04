import unittest

import torch
from tensordict import TensorDict

from rl.rma_policy import LATENT_WIDTH, RmaActorCritic, RmaPPO
from rl.runner import RobotRunner
from rl.symmetry import mirror_locomotion_data, mirror_policy_history


def example_observations():
    return TensorDict({
        "policy": torch.randn(8, 28),
        "policy_history": torch.randn(8, 112),
        "critic": torch.randn(8, 31),
        "parking_context": torch.randn(8, 8),
        "parking_target": torch.randn(8, 3),
        "rma_factors": torch.randn(8, 8),
        "rma_history": torch.randn(8, 25 * 28),
    }, batch_size=[8])


class RmaTests(unittest.TestCase):
    def test_student_actor_responds_to_history_and_ignores_privileged_factors(self):
        obs = example_observations()
        groups = {"policy": ["policy", "policy_history"], "critic": ["critic"]}
        policy = RmaActorCritic(obs, groups, 6, mode="student", history_steps=25)
        before = policy.get_actor_obs(obs)
        obs["rma_factors"].add_(3.0)
        torch.testing.assert_close(policy.get_actor_obs(obs), before)
        obs["rma_history"][:, -28:].add_(3.0)
        after = policy.get_actor_obs(obs)
        torch.testing.assert_close(after[:, :-LATENT_WIDTH], before[:, :-LATENT_WIDTH])
        self.assertFalse(torch.allclose(after[:, -LATENT_WIDTH:], before[:, -LATENT_WIDTH:]))

    def test_student_updates_only_its_encoder(self):
        obs = example_observations()
        groups = {"policy": ["policy", "policy_history"], "critic": ["critic"]}
        policy = RmaActorCritic(obs, groups, 6, mode="student", history_steps=25)
        ppo = RmaPPO(policy, device="cpu")
        runner = RobotRunner.__new__(RobotRunner)
        runner.alg = ppo
        runner.limit_exploration(0.08)
        with torch.inference_mode():
            policy.act(obs)
        before = {name: p.detach().clone() for name, p in policy.named_parameters()}
        metrics = ppo._train_adapter(obs, updates=1)
        torch.testing.assert_close(policy.action_std.mean(), torch.tensor(0.08))
        self.assertGreater(metrics["rma_latent_mae"], 0.0)
        changed = [name for name, p in policy.named_parameters() if not torch.equal(before[name], p)]
        self.assertTrue(changed)
        self.assertTrue(all(name.startswith("rma_student.") for name in changed))

    def test_finetune_action_alignment_keeps_actor_frozen_and_masks_symmetric(self):
        obs = example_observations()
        mask = torch.zeros((8, 2), dtype=torch.bool)
        mask[:2, 0] = True
        mask[2:6, 1] = True
        obs["rma_action_mask"] = mask
        groups = {"policy": ["policy", "policy_history"], "critic": ["critic"]}
        policy = RmaActorCritic(obs, groups, 6, mode="finetune", history_steps=25)
        ppo = RmaPPO(policy, adapter_action_weight=0.5, device="cpu")
        ppo._sample_batch = lambda observations: observations
        metrics = ppo._train_adapter(obs, updates=1)
        self.assertGreater(metrics["rma_action_alignment"], 0.0)
        self.assertAlmostEqual(metrics["rma_action_turn_fraction"], 0.25)
        self.assertAlmostEqual(metrics["rma_action_terrain_fraction"], 0.5)
        self.assertTrue(all(param.grad is None for param in policy.actor.parameters()))
        self.assertTrue(all(param.grad is None for param in policy.rma_teacher.parameters()))
        mirrored, _ = mirror_locomotion_data(obs=obs)
        torch.testing.assert_close(mirrored["rma_action_mask"][8:], mask)

    def test_teacher_aux_updates_only_teacher_encoder_and_decouples_optimizers(self):
        obs = example_observations()
        groups = {"policy": ["policy", "policy_history"], "critic": ["critic"]}
        policy = RmaActorCritic(obs, groups, 6, mode="teacher", history_steps=25)
        ppo = RmaPPO(policy, learning_rate=1.5e-5, device="cpu")
        self.assertGreater(ppo.optimizer.param_groups[1]["lr"], ppo.optimizer.param_groups[0]["lr"])
        self.assertGreaterEqual(ppo.adapter_optimizer.param_groups[0]["lr"], 3e-4)
        before = {name: p.detach().clone() for name, p in policy.named_parameters()}
        metrics = ppo._update_teacher_representation(obs, updates=2)
        self.assertGreater(metrics["rma_factor_recon_mae"], 0.0)
        self.assertGreater(metrics["rma_latent_std"], 0.0)
        changed = [name for name, p in policy.named_parameters() if not torch.equal(before[name], p)]
        self.assertTrue(changed)
        self.assertTrue(all(name.startswith("rma_teacher.") for name in changed))

    def test_support_tuning_updates_only_roll_history_and_retains_constant_rate_response(self):
        obs = example_observations()
        obs["rma_action_mask"] = torch.zeros(8, 3, dtype=torch.bool)
        obs["support_active"] = torch.arange(8)[:, None] >= 4
        groups = {"policy": ["policy", "policy_history"], "critic": ["critic"]}
        policy = RmaActorCritic(obs, groups, 6, mode="finetune", history_steps=25)
        ppo = RmaPPO(policy, support_retention_weight=2.0, support_roll_seed=0.6, support_only_updates=True,
                     num_learning_epochs=1, num_mini_batches=1, device="cpu")
        tuning = ppo.support_tuning
        tuning.initialize()
        ppo.init_storage("rl", 8, 2, obs, [6])
        with torch.inference_mode():
            for _ in range(2):
                ppo.act(obs)
                ppo.process_env_step(obs, torch.randn(8), torch.zeros(8, dtype=torch.bool), {})
            ppo.compute_returns(obs)
        losses = ppo.update()
        self.assertGreater(losses["support_retention_loss"], 0.0)
        frozen = [i for i in range(tuning.first.shape[1]) if i not in tuning.columns.tolist()]
        self.assertTrue(torch.equal(tuning.first[:, frozen], tuning.reference[0].weight[:, frozen]))
        feature = policy.get_actor_obs(obs)
        feature[:, tuning.columns] = feature[:, tuning.columns[:1]]
        torch.testing.assert_close(policy.actor(feature), tuning.reference(feature))

    def test_kl_schedule_preserves_teacher_learning_rate_during_optimizer_step(self):
        obs = example_observations()
        groups = {"policy": ["policy", "policy_history"], "critic": ["critic"]}
        policy = RmaActorCritic(obs, groups, 6, mode="teacher", history_steps=25)
        ppo = RmaPPO(
            policy, learning_rate=1e-4, schedule="adaptive", desired_kl=0.01,
            num_learning_epochs=1, num_mini_batches=1,
            teacher_lr_scale=8.0, teacher_context_lr_scale=1.0, device="cpu",
        )
        ppo.init_storage("rl", 8, 2, obs, [6])
        with torch.inference_mode():
            for _ in range(2):
                ppo.act(obs)
                ppo.process_env_step(obs, torch.randn(8), torch.zeros(8, dtype=torch.bool), {})
            ppo.compute_returns(obs)
        # Force a KL above the upper threshold in the first and only PPO minibatch.
        ppo.storage.mu.add_(1)
        step_rates = []

        def record_rates(optimizer, *_):
            step_rates.append(tuple(group["lr"] for group in optimizer.param_groups))

        ppo.optimizer.register_step_pre_hook(record_rates)
        metrics = ppo.update()
        self.assertAlmostEqual(metrics["rma_backbone_lr"], 1e-4 / 1.5)
        self.assertAlmostEqual(metrics["rma_teacher_lr"], 8.0 * metrics["rma_backbone_lr"])
        self.assertAlmostEqual(metrics["rma_adapter_lr"], 3e-4)
        self.assertTrue(step_rates)
        for backbone_lr, teacher_lr in step_rates:
            self.assertAlmostEqual(teacher_lr, 8.0 * backbone_lr)

    def test_mirror_preserves_factors_and_transforms_full_history(self):
        obs = example_observations()
        combined, _ = mirror_locomotion_data(obs=obs)
        torch.testing.assert_close(combined["rma_factors"][8:], obs["rma_factors"])
        torch.testing.assert_close(
            combined["rma_history"][8:], mirror_policy_history(obs["rma_history"], frame_dim=28),
        )
