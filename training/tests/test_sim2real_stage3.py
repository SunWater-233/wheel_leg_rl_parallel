import unittest
from types import SimpleNamespace

from tensordict import TensorDict
import torch

from configs.experiment import TRAINING_DIR, _merge_config, load_config, runner_config
from rl.symmetry import (
    mirror_actions,
    mirror_critic_obs,
    mirror_locomotion_data,
    mirror_policy_frame,
)
from robots.wheel_leg_locomotion import WheelLegLocomotionEnv
from tasks.rewards.scut_rough import ScutRoughReward


class Sim2RealStage3Test(unittest.TestCase):
    def test_stage3_config_loads_and_preserves_upright_settings(self):
        cfg = load_config(TRAINING_DIR / "configs/v02_sim2real_stage3_sym_robust.toml")
        loco = cfg["task"]["locomotion"]
        dr = cfg["task"]["domain_randomization"]
        tracking = cfg["task"]["scut_rough_reward"]["tracking"]
        motion = cfg["task"]["scut_rough_reward"]["motion"]
        sym = cfg["ppo"]["algorithm"]["symmetry"]

        self.assertEqual(loco["leg_target_delay_steps"], [4, 11])
        self.assertEqual(loco["leg_target_lpf_tau_s"], [0.0, 0.012])
        self.assertEqual(loco["wheel_target_delay_steps_range"], [5, 11])
        self.assertEqual(dr["leg_kv_scale"], [0.35, 1.25])
        self.assertEqual(dr["body_mass_scale"], [0.82, 1.25])
        self.assertEqual(dr["spring_force_scale"], [0.40, 1.25])
        # Upright constraints stay strict (never relaxed)
        self.assertAlmostEqual(tracking["forward_upright_pitch_scale"], 0.30)
        self.assertGreaterEqual(tracking["pitch_penalty_weight"], 2.2)
        self.assertGreaterEqual(tracking["roll_penalty_weight"], 2.4)
        self.assertGreater(motion["leg_action_overflow_weight"], 0.0)
        self.assertTrue(sym["enabled"])

        rcfg = runner_config(cfg["ppo"], actor_history_steps=loco["actor_history_steps"])
        self.assertNotIn("symmetry", rcfg["algorithm"])
        self.assertIn("symmetry_cfg", rcfg["algorithm"])
        self.assertEqual(rcfg["algorithm"]["symmetry_cfg"]["data_augmentation_func"], "rl.symmetry:mirror_locomotion_data")
        self.assertTrue(rcfg["algorithm"]["symmetry_cfg"]["use_data_augmentation"])
        self.assertTrue(rcfg["algorithm"]["symmetry_cfg"]["use_mirror_loss"])

        # Existing Stage 2 config keeps symmetry disabled and omits symmetry_cfg
        s2 = load_config(TRAINING_DIR / "configs/v02_sim2real_stage2_robust.toml")
        rcfg2 = runner_config(s2["ppo"], actor_history_steps=s2["task"]["locomotion"]["actor_history_steps"])
        self.assertNotIn("symmetry_cfg", rcfg2["algorithm"])
        self.assertNotIn("symmetry", rcfg2["algorithm"])

    def test_stage3_validators_reject_invalid_settings(self):
        with self.assertRaises(ValueError):
            _merge_config({"task": {"locomotion": {"leg_target_lpf_tau_s": [0.01, 0.005]}}})
        with self.assertRaises(ValueError):
            _merge_config({"task": {"locomotion": {"leg_target_lpf_tau_s": [-0.001, 0.01]}}})
        with self.assertRaises(ValueError):
            _merge_config({"task": {"locomotion": {"leg_target_lpf_tau_s": [0.0, 0.08]}}})
        with self.assertRaises(ValueError):
            _merge_config({"task": {"scut_rough_reward": {"motion": {"leg_action_overflow_weight": -0.1}}}})
        with self.assertRaises(ValueError):
            _merge_config({
                "ppo": {
                    "algorithm": {
                        "symmetry": {"enabled": True, "use_data_augmentation": False, "use_mirror_loss": False}
                    }
                }
            })
        with self.assertRaises(ValueError):
            _merge_config({
                "ppo": {"algorithm": {"symmetry": {"enabled": True, "mirror_loss_coeff": -0.5}}}
            })

    def test_mirror_symmetry_is_involution_and_physically_exact(self):
        torch.manual_seed(42)
        batch = 4
        policy = torch.randn(batch, 28)
        history = torch.randn(batch, 4 * 28)
        critic = torch.randn(batch, 28 + 3 + 2 + 14)
        actions = torch.randn(batch, 6)
        obs = TensorDict({"policy": policy, "policy_history": history, "critic": critic}, batch_size=[batch])

        # Check exact sign flips and L/R swaps on a known pure-spin state
        spin = torch.zeros(1, 28)
        spin[0, 0] = 1.2   # cmd_vx -> stays +1.2
        spin[0, 1] = 2.0   # cmd_wz -> becomes -2.0
        spin[0, 4] = 0.3   # gyro_x -> becomes -0.3
        spin[0, 5] = 0.4   # gyro_y -> stays +0.4
        spin[0, 6] = 2.0   # gyro_z -> becomes -2.0
        spin[0, 7] = 0.1   # grav_x -> stays +0.1
        spin[0, 8] = 0.2   # grav_y -> becomes -0.2
        spin[0, 9] = -0.97 # grav_z -> stays -0.97
        spin[0, 10:14] = torch.tensor([0.1, 0.2, 0.3, 0.4])
        spin[0, 18:20] = torch.tensor([-7.5, 7.5])  # w_L, w_R during +wz spin
        spin[0, 26:28] = torch.tensor([1.02, 1.08]) # h_L*5, h_R*5
        mir = mirror_policy_frame(spin)
        self.assertAlmostEqual(mir[0, 0].item(), 1.2, places=6)
        self.assertAlmostEqual(mir[0, 1].item(), -2.0, places=6)
        self.assertAlmostEqual(mir[0, 4].item(), -0.3, places=6)
        self.assertAlmostEqual(mir[0, 5].item(), 0.4, places=6)
        self.assertAlmostEqual(mir[0, 6].item(), -2.0, places=6)
        self.assertAlmostEqual(mir[0, 7].item(), 0.1, places=6)
        self.assertAlmostEqual(mir[0, 8].item(), -0.2, places=6)
        self.assertAlmostEqual(mir[0, 9].item(), -0.97, places=6)
        torch.testing.assert_close(mir[0, 10:14], torch.tensor([0.2, 0.1, 0.4, 0.3]))
        torch.testing.assert_close(mir[0, 18:20], torch.tensor([7.5, -7.5]))
        torch.testing.assert_close(mir[0, 26:28], torch.tensor([1.08, 1.02]))

        # Involution: mirror(mirror(x)) == x
        torch.testing.assert_close(mirror_policy_frame(mirror_policy_frame(policy)), policy)
        torch.testing.assert_close(mirror_critic_obs(mirror_critic_obs(critic)), critic)
        torch.testing.assert_close(mirror_actions(mirror_actions(actions)), actions)

        # RSL-RL 3 call patterns
        obs_aug, act_aug = mirror_locomotion_data(obs=obs, actions=actions, env=None)
        self.assertEqual(obs_aug.batch_size[0], 2 * batch)
        self.assertEqual(act_aug.shape, (2 * batch, 6))
        torch.testing.assert_close(obs_aug["policy"][:batch], policy)
        torch.testing.assert_close(act_aug[:batch], actions)
        torch.testing.assert_close(obs_aug["critic"][batch:, 28:31], critic[:, 28:31] * torch.tensor([1.0, -1.0, 1.0]))
        torch.testing.assert_close(obs_aug["critic"][batch:, 31:33], critic[:, [32, 31]])
        torch.testing.assert_close(obs_aug["critic"][batch:, 33:40], critic[:, 40:47])
        torch.testing.assert_close(obs_aug["critic"][batch:, 40:47], critic[:, 33:40])

        obs_only, act_none = mirror_locomotion_data(obs=obs, actions=None, env=None)
        self.assertIsNone(act_none)
        self.assertEqual(obs_only.batch_size[0], 2 * batch)

        obs_none, act_only = mirror_locomotion_data(obs=None, actions=actions, env=None)
        self.assertIsNone(obs_none)
        self.assertEqual(act_only.shape, (2 * batch, 6))

    def test_leg_lpf_filters_legs_only_and_attenuates_high_frequency(self):
        env = object.__new__(WheelLegLocomotionEnv)
        env.physics_dt = 0.002
        env.leg_lpf_alpha = torch.tensor([[1.0], [0.002 / (0.010 + 0.002)]])
        env._filtered_leg_actions = torch.zeros((2, 4))

        cmd = torch.tensor([[1.0, 1.0, 1.0, 1.0, 3.0, -3.0], [1.0, 1.0, 1.0, 1.0, 4.0, -4.0]])
        out1 = env._filter_leg_actions(cmd)
        # Env 0 (tau=0, alpha=1) passes through immediately; Env 1 (tau=10ms) moves 1/6 of the way; wheels untouched.
        torch.testing.assert_close(out1[0, :4], torch.ones(4))
        torch.testing.assert_close(out1[1, :4], torch.full((4,), 1.0 / 6.0))
        torch.testing.assert_close(out1[:, 4:], cmd[:, 4:])

    def test_leg_action_overflow_penalty_targets_only_excess_above_clamp(self):
        cfg = _merge_config({"task": {"scut_rough_reward": {"motion": {"leg_action_overflow_weight": 0.25}}}})["task"]
        # Zero out all other motion weights to isolate overflow term
        for k in list(cfg["scut_rough_reward"]["motion"]):
            if k not in ("leg_action_overflow_weight", "wheel_gap_threshold", "wheel_gap_scale"):
                cfg["scut_rough_reward"]["motion"][k] = 0.0
        cfg["scut_rough_reward"]["motion"]["wheel_gap_scale"] = 0.0

        env = SimpleNamespace(
            cfg=cfg,
            commands=torch.zeros((2, 3)),
            last_actions=torch.zeros((2, 6)),
            control_dt=0.02,
            leg_action_scale=0.20,
            robot=SimpleNamespace(n_links=2),
            wheel_links=[0, 1],
        )
        rew = ScutRoughReward(env)
        wheels = torch.zeros((2, 2, 3))
        quat = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
        actions = torch.tensor([
            [1.75, -1.75, 0.5, -0.5, 5.0, -5.0],   # exactly inside +/-1.75 leg bound -> 0 overflow
            [3.75, 0.0, -2.75, 0.0, 5.0, -5.0],    # excess 2.0 and 1.0 -> 0.25 * (4 + 1) = 1.25
        ])
        cost = rew._motion_cost(actions, torch.zeros((2, 6)), wheels, quat)
        torch.testing.assert_close(cost, torch.tensor([0.0, 1.25]))


if __name__ == "__main__":
    unittest.main()
