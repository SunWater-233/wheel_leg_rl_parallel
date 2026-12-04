"""Tests for explicit 500 Hz leg torque PD actuator with torque LPF and feedback lag."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch

from configs.experiment import load_config
from configs.schema import validate_settings
from tasks.leg_actuator import LegTorqueActuator, torque_step_update


class _DummyRobot:
    def __init__(self, num_envs):
        self.q = torch.zeros((num_envs, 4))
        self.dq = torch.zeros((num_envs, 4))
        self.kp = torch.full((num_envs, 4), 100.0)
        self.kv = torch.full((num_envs, 4), 4.0)
        self.last_force = None

    def get_dofs_kp(self, dofs):
        return self.kp.clone()

    def get_dofs_kv(self, dofs):
        return self.kv.clone()

    def set_dofs_kp(self, values, dofs):
        self.kp[:] = torch.as_tensor(values)

    def set_dofs_kv(self, values, dofs):
        self.kv[:] = torch.as_tensor(values)

    def get_dofs_position(self, dofs, envs_idx=None):
        return self.q if envs_idx is None else self.q[envs_idx]

    def get_dofs_velocity(self, dofs, envs_idx=None):
        return self.dq if envs_idx is None else self.dq[envs_idx]

    def control_dofs_force(self, force, dofs):
        self.last_force = force.clone()


class LegActuatorTests(unittest.TestCase):
    def test_torque_step_update_lpf_clamp_and_unpowered(self):
        torque = torch.zeros((2, 4))
        target = torch.tensor([[1.0, -1.0, 0.1, 0.0], [0.1, 0.1, 0.1, 0.1]])
        q_fb = torch.zeros((2, 4))
        dq_fb = torch.tensor([[0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 0.0, 0.0]])
        kp = torch.full((2, 4), 100.0)
        kv = torch.full((2, 4), 4.0)
        alpha = torch.full((2, 1), 0.2)
        powered = torch.tensor([[True], [False]])
        out = torque_step_update(torque, target, q_fb, dq_fb, kp, kv, 40.0, alpha, powered)
        # Env 0: raw PD = [100->40, -100->-40, 10-4=6, -8], scaled by alpha=0.2
        torch.testing.assert_close(out[0], torch.tensor([8.0, -8.0, 1.2, -1.6]))
        # Env 1: unpowered zeroes output
        torch.testing.assert_close(out[1], torch.zeros(4))

    def test_ring_buffer_fb_and_vel_delay_indexing(self):
        robot = _DummyRobot(num_envs=2)
        env = SimpleNamespace(
            robot=robot,
            leg_dofs=[0, 1, 2, 3],
            physics_dt=0.002,
            leg_torque_limit=40.0,
            num_envs=2,
            commands=torch.zeros((2, 3)),
            all_envs=torch.arange(2),
            leg_bias=torch.zeros(4),
            auto_commands=False,
        )
        # Deterministic midpoint: tau_lpf=0.008 (alpha=0.2), fb_delay=1, vel_delay=2
        act = LegTorqueActuator(env, tau_lpf_range=(0.008, 0.008), fb_delay_range=(1, 1), vel_delay_range=(2, 2))
        self.assertTrue(torch.all(robot.kp == 0.0))
        self.assertTrue(torch.all(robot.kv == 0.0))
        torch.testing.assert_close(act.alpha, torch.full((2, 1), 0.2))
        act.target.zero_()

        # Step 0: q=0.1, dq=1.0 -> fb_delay=1 reads reset q=0.0, vel_delay=2 reads reset dq=0.0 => tau=0
        robot.q.fill_(0.1)
        robot.dq.fill_(1.0)
        act.apply()
        torch.testing.assert_close(robot.last_force, torch.zeros((2, 4)))

        # Step 1: q=0.2, dq=2.0 -> fb_delay=1 reads q(step 0)=0.1, dq_lag=3 reads dq=0.0 => tau_pd=-10, tau=-2
        robot.q.fill_(0.2)
        robot.dq.fill_(2.0)
        act.apply()
        torch.testing.assert_close(robot.last_force, torch.full((2, 4), -2.0))

        # Step 2: q=0.3, dq=3.0 -> fb_delay=1 reads q(step 1)=0.2, dq_lag=3 still reads reset dq=0.0 => tau_pd=-20
        robot.q.fill_(0.3)
        robot.dq.fill_(3.0)
        act.apply()
        torch.testing.assert_close(robot.last_force, torch.full((2, 4), -2.0 + 0.2 * (-20.0 - (-2.0))))

        # Step 3: q=0.4, dq=4.0 -> fb_delay=1 reads q(step 2)=0.3, dq_lag=3 now reads dq(step 0)=1.0 => tau_pd=-30-4=-34
        robot.q.fill_(0.4)
        robot.dq.fill_(4.0)
        act.apply()
        prev = -2.0 + 0.2 * (-18.0)
        torch.testing.assert_close(robot.last_force, torch.full((2, 4), prev + 0.2 * (-34.0 - prev)))

    def test_schema_validation_for_leg_actuator_fields(self):
        cfg = deepcopy(load_config())
        loc = cfg["task"]["locomotion"]
        loc["leg_torque_lpf_tau_s"] = [0.004, 0.010]
        loc["leg_fb_delay_steps"] = [0, 2]
        loc["leg_vel_delay_steps"] = [1, 3]
        validate_settings(cfg)

        bad_tau = deepcopy(cfg)
        bad_tau["task"]["locomotion"]["leg_torque_lpf_tau_s"] = [0.0, 0.08]
        with self.assertRaises(ValueError):
            validate_settings(bad_tau)

        bad_vel = deepcopy(cfg)
        bad_vel["task"]["locomotion"]["leg_vel_delay_steps"] = [0, 7]
        with self.assertRaises(ValueError):
            validate_settings(bad_vel)

    def test_leg_feedback_scope_columns_and_roll_dc_projection(self):
        from rl.support_tuning import LEG_FEEDBACK_FEATURE_INDICES, RollHistoryTuning
        actor = torch.nn.Sequential(torch.nn.Linear(147, 16), torch.nn.ELU(), torch.nn.Linear(16, 6))
        policy = SimpleNamespace(
            actor=actor,
            mode="finetune",
            actor_obs_normalization=False,
            velocity_encoder=[SimpleNamespace(in_features=140)],
        )
        tuning = RollHistoryTuning(policy, retention_weight=5.0, seed_strength=0.0, scope="leg_feedback")
        tuning.initialize()
        self.assertEqual(len(tuning.columns), 5 * len(LEG_FEEDBACK_FEATURE_INDICES))
        # Verify wheel/pitch columns get zero gradient while leg_vel column gets nonzero gradient
        x = torch.randn(4, 147)
        loss = actor(x).square().mean()
        loss.backward()
        grad = actor[0].weight.grad
        # Index 5 is gyro_y (pitch rate) -> must be frozen!
        self.assertEqual(float(grad[:, 5].abs().max()), 0.0)
        # Index 18 is wheel_L vel -> must be frozen!
        self.assertEqual(float(grad[:, 18].abs().max()), 0.0)
        # Index 14 is hip_L vel -> must be trainable!
        self.assertGreater(float(grad[:, 14].abs().max()), 0.0)
        # Verify DC projection on roll columns
        with torch.no_grad():
            actor[0].weight[:, tuning.roll_columns] += 1.0
        tuning.project()
        diff_mean = (actor[0].weight[:, tuning.roll_columns] - tuning.reference[0].weight[:, tuning.roll_columns]).mean(dim=1)
        torch.testing.assert_close(diff_mean, torch.zeros_like(diff_mean), atol=1e-6, rtol=0.0)

    def test_leg_diff_curvature_weight_only_penalizes_antisymmetric_mode(self):
        cfg = deepcopy(load_config())
        cfg["task"]["scut_rough_reward"]["motion"]["leg_diff_curvature_weight"] = 2.0
        validate_settings(cfg)

        bad = deepcopy(cfg)
        bad["task"]["scut_rough_reward"]["motion"]["leg_diff_curvature_weight"] = -0.1
        with self.assertRaises(ValueError):
            validate_settings(bad)


if __name__ == "__main__":
    unittest.main()
