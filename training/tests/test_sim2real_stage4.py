import math
from types import SimpleNamespace
import unittest

import torch

from configs.experiment import TRAINING_DIR, load_config
from tasks.commands.special_mode import SpecialModeUniformVelocityCommand
from tasks.randomization.events import update_parking_pitch_wrench
from tasks.rewards.scut_rough import BrakingPitchCost, FlatStartStopCost, ParkingPitchBandCost


class Sim2RealStage4Test(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(TRAINING_DIR / "configs/v02_sim2real_stage4_start_stop.toml")

    def test_short_push_starts_and_ends_at_rest_without_leaking_across_reset(self):
        settings = self.cfg["task"]["locomotion"]["special_mode_commands"]
        settings["start_stop"]["flat_episode_fraction"] = 1.0
        sampler = SpecialModeUniformVelocityCommand(
            settings, num_envs=2, device="cpu",
            default_forward_range=(-2.5, 2.5), default_yaw_range=(-10.0, 10.0),
        )
        ids = torch.tensor([1])
        sampler.select_start_stop(ids)
        rest, dwell = sampler.sample(ids)
        torch.testing.assert_close(rest, torch.zeros_like(rest))
        self.assertTrue(1.50 <= dwell.item() <= 2.50)
        drive, dwell = sampler.sample(ids)
        self.assertTrue(1.0 <= abs(drive[0, 0].item()) <= 2.5)
        self.assertEqual(drive[0, 1].item(), 0.0)
        self.assertTrue(0.55 <= dwell.item() <= 1.40)
        torch.testing.assert_close(sampler.sample(ids)[0], rest)
        sampler.reset(ids)
        self.assertFalse(sampler.start_stop_env.any())
        sampler.select_start_stop(ids)
        torch.testing.assert_close(sampler.sample(ids)[0], rest)

    def test_reward_tracks_both_directions_and_preserves_parking_anchor_through_contact_loss(self):
        settings = self.cfg["task"]["scut_rough_reward"]["flat_start_stop"]
        cost = FlatStartStopCost(torch.zeros((2, 3)), settings, 0.02)
        active = torch.ones(2, dtype=torch.bool)
        inactive = ~active
        zero = torch.zeros(2)
        origin = torch.zeros((2, 2))
        goals = torch.tensor([1.0, -1.0])
        against = torch.tensor([[-0.06, 0.0], [0.06, 0.0]])
        cost(origin, zero, goals, zero, zero, inactive, active, active)
        launch = cost(against, zero, goals, zero, zero, inactive, active, active)
        self.assertGreater(settings["launch_reverse_weight"], 0.0)
        torch.testing.assert_close(launch, torch.full((2,), settings["launch_reverse_weight"]))

        cost(against, zero, zero, zero, zero, active, inactive, active)
        during_lift = cost(origin, zero, zero, zero, zero, active, inactive, inactive)
        torch.testing.assert_close(during_lift, zero)
        after_landing = cost(origin, zero, zero, zero, zero, active, inactive, active)
        self.assertTrue((after_landing > 0).all())
        cost.reset(torch.arange(2))
        torch.testing.assert_close(cost(origin, zero, zero, zero, zero, active, inactive, active), zero)

    def test_parking_band_cost_resolves_pitch_resonance_and_resets_on_exit(self):
        cfg = load_config(TRAINING_DIR / "configs/v02_sim2real_stage4_park_leso.toml")
        park = cfg["task"]["scut_rough_reward"]["flat_start_stop"]
        dt = 0.02
        cost = ParkingPitchBandCost(torch.zeros((4, 3)), dt, park["park_pitch_band_weight"],
                                    park["park_pitch_band_scale"])
        frequency = torch.tensor([0.0, 2.0, 7.0, 23.0])
        gate = torch.ones(4)
        values = torch.stack([
            cost(0.04 * (2.0 * math.pi * frequency * tick * dt + 0.3).sin(), gate)
            for tick in range(250)
        ])
        mean = values[50:].mean(dim=0)
        self.assertLess(mean[0], 1e-9)
        self.assertGreater(mean[2], 5.0 * mean[1])
        self.assertGreater(mean[2], 5.0 * mean[3])

        stopped = cost(torch.full((4,), 0.2), torch.zeros(4))
        torch.testing.assert_close(stopped, torch.zeros(4))
        torch.testing.assert_close(cost(torch.full((4,), -0.1), gate), torch.zeros(4))
        cost.reset(torch.tensor([1]))
        self.assertFalse(cost.active[1])
        self.assertTrue(cost.active[0])

    def test_parking_pitch_excitation_uses_heading_and_preserves_other_wrenches(self):
        count = 6
        yaw = torch.tensor([math.pi / 2] + [0.0] * (count - 1))
        env = SimpleNamespace(
            episode_length_buf=torch.tensor([15, 15, 15, 15, 15, 100]),
            control_dt=0.02,
            park_pitch_offset=torch.zeros(count),
            park_pitch_frequency=torch.full((count,), 7.0),
            park_pitch_strength=torch.ones(count),
            parking_reference=SimpleNamespace(valid=torch.tensor([True, True, False, True, True, True])),
            surface=torch.tensor([0, 0, 0, 0, 1, 0]),
            goals=torch.zeros((count, 3)),
            height_rate=torch.zeros(count),
            robot=SimpleNamespace(get_quat=lambda: None),
            _yaw_from_quat=lambda _quat: yaw,
            ext_wrench=torch.ones((count, 6)),
            park_pitch_wrench=torch.zeros((count, 6)),
        )
        env.goals[1, 0] = 0.30
        contacts = torch.ones((count, 2), dtype=torch.bool)
        contacts[3, 0] = False
        update_parking_pitch_wrench(env, torch.ones(count, dtype=torch.bool), contacts)
        expected = env.ext_wrench.clone()
        expected[0, 3] -= math.sin(math.pi * 0.3 / 1.2)**2 * math.sin(math.tau * 7.0 * 0.3)
        torch.testing.assert_close(env.park_pitch_wrench, expected)
        torch.testing.assert_close(env.ext_wrench, torch.ones_like(expected))

    def test_stepdown_brake_config_and_recontact_trigger(self):
        cfg = load_config(TRAINING_DIR / "configs/v02_sim2real_stage4_stepdown_brake.toml")
        braking = cfg["task"]["scut_rough_reward"]["braking"]
        self.assertTrue(braking["enabled"])
        self.assertTrue(braking["preserve_across_airborne"])
        self.assertTrue(braking["terrain_surfaces"])
        self.assertTrue(braking["recontact_trigger"])
        self.assertAlmostEqual(braking["recovery_seconds"], 1.50, places=5)
        self.assertEqual(cfg["task"]["locomotion"]["terrain_commands"]["stop_duration_range"], [1.4, 2.4])

        cost = BrakingPitchCost(torch.zeros((2, 3)), braking, dt=0.02)
        zero = torch.zeros(2)
        # Env 0: zero-command already active while unloaded off a stair, then lands with +1.5 m/s momentum.
        # Env 1: cruising at +1.0 m/s, drops off stair and releases stick mid-air, then lands at +1.4 m/s.
        cost(
            torch.tensor([0.0, 1.0]), torch.tensor([0.0, 1.0]), torch.tensor([0.0, 1.0]),
            zero, zero, eligible=torch.tensor([True, True]), suspended=torch.tensor([False, False]),
        )
        # Unloaded / mid-air step with goal=0 on both envs.
        c_air = cost(
            zero, zero, torch.tensor([1.5, 1.4]),
            zero, zero, eligible=torch.tensor([False, False]), suspended=torch.tensor([True, True]),
        )
        torch.testing.assert_close(c_air, zero)
        self.assertTrue(cost.was_unloaded.all().item())
        # Touchdown with residual forward speed: both should brake along +1 with physical 4 m/s^2 envelope.
        cost(
            zero, zero, torch.tensor([1.5, 1.4]),
            zero, zero, eligible=torch.tensor([True, True]), suspended=torch.tensor([False, False]),
        )
        self.assertEqual(cost.direction[0].item(), 1.0)
        self.assertEqual(cost.direction[1].item(), 1.0)
        self.assertAlmostEqual(cost.reference_forward[0].item(), 1.42, places=5)
        self.assertAlmostEqual(cost.reference_forward[1].item(), 1.32, places=5)
        # Surging forward across several ticks should exceed the 0.05 m tolerance and incur positive cost.
        for _ in range(4):
            surge_cost = cost(
                zero, zero, torch.tensor([2.5, 2.5]),
                zero, zero, eligible=torch.tensor([True, True]), suspended=torch.tensor([False, False]),
            )
        self.assertTrue((cost.distance_error > braking["distance_tolerance"]).all().item())
        self.assertTrue((surge_cost > 0.0).all().item())

    def test_park_calm_bonus_config_and_band_state(self):
        cfg = load_config(TRAINING_DIR / "configs/v02_rma_scratch_finetune_park_calm_bonus.toml")
        park = cfg["task"]["scut_rough_reward"]["flat_start_stop"]
        self.assertGreater(park["park_calm_bonus_weight"], 0.0)
        self.assertGreater(park["park_calm_pitch_scale"], 0.0)
        self.assertGreater(park["park_calm_band_scale"], 0.0)
        self.assertGreater(park["park_calm_wheel_scale"], 0.0)

        # Even with zero negative band weight, ParkingPitchBandCost tracks last_filtered for the calm bonus.
        band = ParkingPitchBandCost(torch.zeros((2, 3)), dt=0.02, weight=0.0, scale=0.012)
        gate = torch.ones(2)
        for step in range(20):
            osc = torch.tensor([0.0, 0.05 * math.sin(math.tau * 7.0 * step * 0.02)])
            penalty = band(osc, gate)
            torch.testing.assert_close(penalty, torch.zeros(2))
        self.assertAlmostEqual(band.last_filtered[0].item(), 0.0, places=6)
        self.assertGreater(abs(band.last_filtered[1].item()), 0.01)
