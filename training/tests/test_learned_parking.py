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


if __name__ == "__main__":
    unittest.main()
