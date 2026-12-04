from types import SimpleNamespace
import unittest

import torch

from tasks.wheel_backlash import WheelBacklash, transmitted_torque


class WheelBacklashTest(unittest.TestCase):
    def test_clearance_transmits_only_compression_and_zero_clearance_is_bilateral(self):
        angle = torch.tensor([0.0, 0.005, 0.015, 0.015, -0.015, 0.0, 0.005])
        speed = torch.tensor([3.0, 3.0, 0.0, -3.0, 0.0, 3.0, -3.0])
        half_gap = torch.tensor([0.01, 0.01, 0.01, 0.01, 0.01, 0.0, 0.0])
        torque = transmitted_torque(angle, speed, half_gap, stiffness=200.0, damping=1.0)
        torch.testing.assert_close(torque, torch.tensor([0.0, 0.0, 1.0, 0.0, -1.0, 3.0, -2.0]))

    def test_motor_moves_through_clearance_before_applying_wheel_torque(self):
        feedback = torch.zeros((2, 2))
        torques = []
        armature = []
        robot = SimpleNamespace(
            get_dofs_kv=lambda _dofs: torch.full((2,), 0.6),
            get_dofs_armature=lambda _dofs: torch.full((2,), 0.005),
            set_dofs_armature=lambda values, _dofs: armature.extend(values),
            get_dofs_position=lambda _dofs, envs_idx=None: feedback if envs_idx is None else feedback[envs_idx],
            get_dofs_velocity=lambda _dofs, envs_idx=None: feedback if envs_idx is None else feedback[envs_idx],
            control_dofs_force=lambda force, _dofs: torques.append(force.clone()),
        )
        env = SimpleNamespace(robot=robot, wheel_dofs=[0, 1], wheel_direction=torch.ones(2),
                              physics_dt=0.002, wheel_torque_limit=5.0, commands=feedback,
                              num_envs=2, all_envs=torch.arange(2))
        actuator = WheelBacklash(env, [0.0, 0.4])
        actuator.target.fill_(1.0)
        for _ in range(12):
            actuator.apply()
        self.assertEqual(armature, [0.0, 0.0])
        self.assertTrue(bool((torques[1][0] > 0).all()))
        torch.testing.assert_close(torques[1][1], torch.zeros(2))
        self.assertTrue(any(bool((step[1] > 0).all()) for step in torques[2:]))
        actuator.reset(torch.tensor([1]))
        torch.testing.assert_close(actuator.position[1], torch.zeros(2))
        torch.testing.assert_close(actuator.velocity[1], torch.zeros(2))
        torch.testing.assert_close(actuator.target[1], torch.zeros(2))
        self.assertTrue(bool((actuator.position[0] > 0).all()))
        actuator.powered[0] = False
        actuator.apply()
        torch.testing.assert_close(torques[-1][0], torch.zeros(2))
        torch.testing.assert_close(actuator.position[0], feedback[0])


if __name__ == "__main__":
    unittest.main()
