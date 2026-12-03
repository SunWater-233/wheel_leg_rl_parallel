"""Check bar-course geometry and the directed post-crossing hold."""

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from configs.schema import TRAINING_DIR, load_config
from tasks.terrains.bar_recovery import BarRecovery
from tasks.terrains.lanes import ScutGroundLanes


class BarRecoveryTests(unittest.TestCase):
    def test_isolated_heights_share_the_original_hard_ridge_and_approach(self):
        config = TRAINING_DIR / "configs/v02_rma_scratch_teacher_terrain_2e.toml"
        settings = load_config(config)["task"]["locomotion"]
        isolated = ScutGroundLanes(settings)
        settings["terrain_curriculum"]["isolated_bars"] = False
        standard = ScutGroundLanes(settings)
        width = round(isolated.lane_width / isolated.spacing)
        lane = isolated.surfaces.index("bars") * isolated.variants
        center = isolated.field.shape[0] // 2
        offset = round(standard.outer_bar_x / standard.spacing)
        ridge = standard.field[center - offset - 3:center - offset + 4, (lane + 2) * width + width // 2] > 0
        for level, height in enumerate((0.04, 0.05, 0.06)):
            profile = isolated.field[:, (lane + level) * width + width // 2]
            self.assertAlmostEqual(profile.max() * isolated.vertical_scale, height)
            np.testing.assert_array_equal(profile[center - 3:center + 4] > 0, ridge)
            self.assertEqual(np.count_nonzero(profile), ridge.sum())
            self.assertAlmostEqual(isolated.spawn_x[lane + level], standard.approach_x - standard.outer_bar_x)

    def test_staged_bar_geometry_keeps_full_course_and_other_lanes(self):
        config = TRAINING_DIR / Path("configs/v02_rma_scratch_teacher_terrain_2d.toml")
        settings = load_config(config)["task"]["locomotion"]
        staged = ScutGroundLanes(settings)
        settings["terrain_curriculum"]["staged_bars"] = False
        standard = ScutGroundLanes(settings)
        section_width = round(staged.lane_width / staged.spacing)
        start = staged.surfaces.index("bars") * staged.variants * section_width
        for level, count, height in ((0, 1, 0.02), (1, 2, 0.04)):
            profile = staged.field[:, start + level * section_width + section_width // 2] > 0
            self.assertEqual(np.count_nonzero(np.diff(profile.astype(np.int8)) == 1), count)
            self.assertAlmostEqual(staged.field[:, start + level * section_width].max() * staged.vertical_scale, height)
        np.testing.assert_array_equal(staged.field[:, :start], standard.field[:, :start])
        np.testing.assert_array_equal(staged.field[:, start + 2 * section_width:],
                                      standard.field[:, start + 2 * section_width:])

    def test_first_bar_requires_both_wheels_and_continuous_directed_motion(self):
        wheel = torch.tensor([[0.40, 0, 0], [-0.40, 0, 0], [0.01, 0, 0]])
        other_wheel = wheel.clone()
        other_wheel[2, 0] = 0.40
        speed = torch.tensor([[0.65, 0, 0], [-0.65, 0, 0], [0.65, 0, 0]])
        env = SimpleNamespace(
            lanes=SimpleNamespace(outer_bar_x=2.5, spacing=0.05), wheel_radius=0.08,
            control_dt=0.02, num_envs=3, surface=torch.zeros(3, dtype=torch.long), pitch_deg=torch.zeros(3),
            wheels=(SimpleNamespace(get_anchor_pos=lambda: wheel),
                    SimpleNamespace(get_anchor_pos=lambda: other_wheel)),
            robot=SimpleNamespace(get_vel=lambda envs_idx: speed[envs_idx]),
        )
        recovery = BarRecovery(env)
        ids = torch.arange(3)
        variant = torch.zeros(3, dtype=torch.long)
        reverse = torch.tensor([False, True, False])
        valid = torch.ones(3, dtype=torch.bool)
        for _ in range(24):
            recovery.observe(ids, variant, reverse, valid)
        self.assertFalse(recovery.recovered.any().item())
        speed[1, 0] = 0
        recovery.observe(ids, variant, reverse, valid)
        torch.testing.assert_close(recovery.recovered[:, 0], torch.tensor([True, False, False]))
        recovery.reset(ids)
        self.assertFalse(recovery.recovered.any().item())
