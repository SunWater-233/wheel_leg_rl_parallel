"""Unit tests for V0.2 Stage 05 closed-chain step-up decoder, 5-height lanes, and config schema."""

import math
import unittest

import numpy as np
import torch

from configs.schema import load_config
from step_up_decoder import (
    StepUpDecoderSpec,
    decode_step_up_leg_targets_np,
    decode_step_up_leg_targets_torch,
    estimate_leg_support_force_np,
    invert_step_up_leg_actions_np,
    vmc_from_unified_legs_np,
    vmc_from_unified_legs_torch,
    wrap_pi_np,
)
from tasks.terrains.stairs_mixed import STEP_UP_SURFACE, StairsMixedLanes


class Stage05StepUpTests(unittest.TestCase):
    def setUp(self):
        self.spec = StepUpDecoderSpec(enabled=True)
        self.nom_u = np.array([-0.585, -0.585, -0.820, -0.820], dtype=np.float64)
        self.bias_u = np.array([-0.0425, -0.0430, 0.0431, 0.0432], dtype=np.float64)

    def test_torch_numpy_decoder_parity_and_invariants(self):
        rng = np.random.default_rng(2026)
        n = 256
        actions = rng.uniform(-10.0, 10.0, size=(n, 4))
        pitches = rng.uniform(math.radians(-42.0), math.radians(42.0), size=(n,))
        prev_u = self.nom_u[None, :] + rng.uniform(-0.35, 0.35, size=(n, 4))

        out_np = np.stack([
            decode_step_up_leg_targets_np(
                actions[i], self.nom_u, self.bias_u, float(pitches[i]), self.spec,
                prev_target_u=prev_u[i], dt=0.02,
            )
            for i in range(n)
        ], axis=0)
        out_th = decode_step_up_leg_targets_torch(
            torch.tensor(actions, dtype=torch.float64),
            torch.tensor(self.nom_u[None, :].repeat(n, axis=0), dtype=torch.float64),
            torch.tensor(self.bias_u[None, :].repeat(n, axis=0), dtype=torch.float64),
            torch.tensor(pitches, dtype=torch.float64),
            self.spec,
            prev_target_u=torch.tensor(prev_u, dtype=torch.float64),
            dt=0.02,
        ).numpy()

        max_diff = float(np.max(np.abs(wrap_pi_np(out_np - out_th))))
        self.assertLess(max_diff, 1e-6)

        l0_np, _, th_np, h_np = vmc_from_unified_legs_np(out_np, pitches)
        l0_th, _, th_th, h_th = vmc_from_unified_legs_torch(
            torch.tensor(out_th, dtype=torch.float64),
            torch.tensor(pitches, dtype=torch.float64),
        )
        self.assertLess(float(np.max(np.abs(l0_np - l0_th.numpy()))), 1e-6)
        self.assertLess(float(np.max(np.abs(h_np - h_th.numpy()))), 1e-6)

        # Hard closed-chain kinematics & 2027 MCU safety redlines
        self.assertGreaterEqual(float(l0_np.min()), self.spec.l0_bounds[0] - 1e-4)
        self.assertLessEqual(float(l0_np.max()), self.spec.l0_bounds[1] + 1e-4)
        self.assertLessEqual(float(np.max(np.abs(np.rad2deg(th_np)))), self.spec.max_target_theta_deg + 1e-3)
        self.assertGreater(float(h_np.min()), 0.035)

    def test_mirror_equivariance(self):
        rng = np.random.default_rng(7)
        actions = rng.uniform(-5.0, 5.0, size=(32, 4))
        pitches = rng.uniform(-0.5, 0.5, size=(32,))
        nom_sym = np.array([-0.585, -0.585, -0.820, -0.820], dtype=np.float64)
        bias_sym = np.array([-0.043, -0.043, 0.043, 0.043], dtype=np.float64)
        prev = nom_sym[None, :] + rng.uniform(-0.3, 0.3, size=(32, 4))
        swap = [1, 0, 3, 2]

        out = decode_step_up_leg_targets_torch(
            torch.tensor(actions),
            torch.tensor(nom_sym[None, :].repeat(32, axis=0)),
            torch.tensor(bias_sym[None, :].repeat(32, axis=0)),
            torch.tensor(pitches),
            self.spec,
            prev_target_u=torch.tensor(prev),
            dt=0.02,
        ).numpy()
        out_swapped = decode_step_up_leg_targets_torch(
            torch.tensor(actions[:, swap]),
            torch.tensor(nom_sym[None, :].repeat(32, axis=0)),
            torch.tensor(bias_sym[None, :].repeat(32, axis=0)),
            torch.tensor(pitches),
            self.spec,
            prev_target_u=torch.tensor(prev[:, swap]),
            dt=0.02,
        ).numpy()
        diff = float(np.max(np.abs(wrap_pi_np(out[:, swap] - out_swapped))))
        self.assertLess(diff, 1e-12)

    def test_action_inversion_and_support_force(self):
        q_pose = self.nom_u + self.bias_u + np.array([0.45, -0.20, -0.35, 0.25])
        act = invert_step_up_leg_actions_np(q_pose, self.nom_u, self.bias_u, self.spec)
        decoded = decode_step_up_leg_targets_np(act, self.nom_u, self.bias_u, 0.0, self.spec)
        l0, _, th, _ = vmc_from_unified_legs_np(decoded, 0.0)
        self.assertTrue(np.all(np.isfinite(act)))
        self.assertTrue(np.all(l0 >= self.spec.l0_bounds[0] - 1e-4))
        self.assertTrue(np.all(np.abs(np.rad2deg(th)) <= self.spec.max_target_theta_deg + 1e-3))

        # Static standing support force sanity check (loaded vs unloaded)
        q_fw = np.array([-0.585, -0.820, -0.585, -0.820]) + np.array([-0.5823, -0.5830, -0.5823, -0.5830])
        fn_l, fn_r = estimate_leg_support_force_np(q_fw, np.array([-4.0, 4.0, 0.0, 0.0]), 0.0)
        self.assertTrue(math.isfinite(fn_l) and math.isfinite(fn_r))

    def test_five_height_stairs_mixed_lanes(self):
        cfg = load_config()
        loco = cfg["task"]["locomotion"]
        loco["enabled"] = True
        loco["terrain"] = "stairs_mixed"
        loco["terrain_traversal"] = True
        loco["stairs_flat_fraction"] = 0.15
        loco["stairs_legacy_fraction"] = 0.0
        loco["step_down_fraction"] = 0.0
        loco["step_up_fraction"] = 0.85
        loco["step_up_heights"] = [0.10, 0.15, 0.18, 0.20, 0.22]
        loco["step_up_variant_weights"] = [0.15, 0.20, 0.25, 0.25, 0.15]
        lanes = StairsMixedLanes(loco)
        self.assertEqual(lanes.variants, 5)
        self.assertEqual(lanes.surfaces, ("flat", STEP_UP_SURFACE))
        self.assertEqual(len(lanes.step_up_boxes_meta), 5)
        self.assertEqual([round(h * 1000) for _, _, h in lanes.step_up_boxes_meta], [100, 150, 180, 200, 220])
        self.assertEqual(len(list(lanes.low_friction_wall_boxes())), 5)


if __name__ == "__main__":
    unittest.main()
