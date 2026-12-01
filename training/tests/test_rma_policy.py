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

    def test_mirror_preserves_factors_and_transforms_full_history(self):
        obs = example_observations()
        combined, _ = mirror_locomotion_data(obs=obs)
        torch.testing.assert_close(combined["rma_factors"][8:], obs["rma_factors"])
        torch.testing.assert_close(
            combined["rma_history"][8:], mirror_policy_history(obs["rma_history"], frame_dim=28),
        )
