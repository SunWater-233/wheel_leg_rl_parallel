import unittest

import numpy as np
import torch
from tensordict import TensorDict

from parking_reference import ParkingReference
from rl.parking_policy import ParkingActorCritic
from rl.symmetry import mirror_locomotion_data


class LearnedParkingTests(unittest.TestCase):
    def test_wrapped_encoders_and_anchor_reset_match_in_numpy_and_torch(self):
        initial = np.array([[3.10, -3.10, 0.2, -0.2, 0.1, -0.1, 0.0]], dtype=np.float32)
        outputs = []
        for ops, convert in ((np, np.asarray), (torch, torch.as_tensor)):
            pose = convert(initial.copy())
            yaw = convert(np.zeros(1, dtype=np.float32))
            quiet = convert(np.zeros((1, 2), dtype=np.float32))
            requested = convert(np.ones(1, dtype=bool))
            reference = ParkingReference(ops, pose)
            for _ in range(20):
                context, _ = reference.update(pose, yaw, quiet, yaw, requested, 0.02)
            np.testing.assert_allclose(np.asarray(context)[0], [0.0] * 7 + [1.0])
            moved = convert(initial.copy())
            moved[0, :2] = convert(np.array([-3.10, 3.10], dtype=np.float32))
            context, _ = reference.update(moved, yaw, quiet, yaw, requested, 0.02)
            outputs.append(np.asarray(context))
            self.assertGreater(float(context[0, 0]), 0.0)
            self.assertLess(float(context[0, 1]), 0.0)
            reference.reset()
            context, _ = reference.update(moved, yaw, quiet, yaw, requested, 0.02)
            np.testing.assert_allclose(np.asarray(context), 0.0)
        np.testing.assert_allclose(outputs[0], outputs[1], atol=1e-6)

    def test_actor_observes_estimates_without_privileged_target(self):
        context = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]])
        obs = TensorDict({
            "policy": torch.zeros((1, 28)),
            "policy_history": torch.zeros((1, 112)),
            "critic": torch.zeros((1, 31)),
            "parking_context": context,
            "parking_target": torch.zeros((1, 3)),
        }, batch_size=[1])
        policy = ParkingActorCritic(obs, {"policy": ["policy", "policy_history"], "critic": ["critic"]}, 6)
        with torch.no_grad():
            first = policy.act_inference(obs)
            obs["parking_target"].fill_(123.0)
            torch.testing.assert_close(first, policy.act_inference(obs))
        mirror, _ = mirror_locomotion_data(obs=obs)
        torch.testing.assert_close(mirror["parking_context"][1], context[0, [1, 0, 3, 2, 5, 4, 6, 7]])
        torch.testing.assert_close(mirror["parking_target"][1], obs["parking_target"][0])

    def test_wheel_position_scale_applies_after_unwrap(self):
        pose = np.array([[3.10, -3.10, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        still_wheels = np.zeros((1, 2), dtype=np.float32)
        zeros = np.zeros(1, dtype=np.float32)
        request = np.ones(1, dtype=bool)
        reference = ParkingReference(np, pose, np.array([4.0, 1.0], dtype=np.float32))
        for _ in range(20):
            reference.update(pose, zeros, still_wheels, zeros, request, 0.02)
        pose[0, :2] = (-3.10, 3.10)
        context, _ = reference.update(pose, zeros, still_wheels, zeros, request, 0.02)
        np.testing.assert_allclose(context[0, :2], (2 * np.pi - 6.20) * np.array([4.0, -1.0]), atol=2e-6)

    def test_estimator_update_uses_symmetry_augmentation(self):
        from rl.parking_policy import ParkingPPO

        obs = TensorDict({
            "policy": torch.randn((4, 28)),
            "policy_history": torch.randn((4, 112)),
            "critic": torch.randn((4, 31)),
            "parking_context": torch.cat((torch.randn((4, 7)), torch.ones((4, 1))), dim=-1),
            "parking_target": torch.cat((torch.randn((4, 2)) * 0.2, torch.ones((4, 1))), dim=-1),
        }, batch_size=[4])
        policy = ParkingActorCritic(obs, {"policy": ["policy", "policy_history"], "critic": ["critic"]}, 6)
        calls = []

        def tracked_mirror(obs=None, actions=None, env=None):
            calls.append(obs.batch_size[0])
            return mirror_locomotion_data(obs=obs, actions=actions, env=env)

        ppo = ParkingPPO(
            policy,
            device="cpu",
            symmetry_cfg={"use_data_augmentation": True, "data_augmentation_func": tracked_mirror},
        )
        metrics = ppo._update_estimator(obs, 2)
        self.assertEqual(len(calls), 2)
        self.assertGreaterEqual(metrics["parking_near_zero_speed_mae_m_s"], 0.0)


if __name__ == "__main__":
    unittest.main()
