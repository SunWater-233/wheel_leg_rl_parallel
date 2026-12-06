"""Unit tests for V0.2 split CAD colliders and vertical-face stairs terrain/config validation."""

import unittest

from configs.schema import load_config
from robots.v02.adapter import _collision_model
from robots.v02.spec import MODEL_PATH
from tasks.terrains import StairsMixedLanes


class SplitCadAndStairsTests(unittest.TestCase):
    def test_split_base_colliders_preserve_guides_and_inertials(self):
        xml = _collision_model(MODEL_PATH, include_visuals=False, use_cad_split_base=True)
        world = xml.find("worldbody")
        body_names = {b.attrib["name"] for b in world.iter("body")}
        self.assertIn("base_link", body_names)
        self.assertIn("front_plate", body_names)
        self.assertIn("rear_plate", body_names)
        guide_bodies = [n for n in body_names if n.startswith("guide_")]
        self.assertEqual(len(guide_bodies), 15)
        assets = xml.find("asset")
        mesh_names = {m.attrib["name"] for m in assets.findall("mesh")}
        self.assertIn("base_link_cad_main_hull", mesh_names)
        self.assertIn("front_plate_cad_hull", mesh_names)
        self.assertIn("rear_plate_cad_hull", mesh_names)

    def test_stairs_mixed_lanes_minimal_and_mixed(self):
        cfg = load_config()["task"]["locomotion"]
        cfg["terrain"] = "stairs_mixed"
        cfg["step_down_fraction"] = 0.5
        cfg["step_up_fraction"] = 0.25
        cfg["stairs_flat_fraction"] = 0.25
        cfg["stairs_legacy_fraction"] = 0.0
        lanes = StairsMixedLanes(cfg)
        self.assertEqual(lanes.surfaces, ("flat", "step_down", "step_up"))
        self.assertAlmostEqual(sum(lanes.surface_weights), 1.0, places=6)
        boxes = list(lanes.deck_boxes())
        self.assertEqual(len(boxes), 6)

        cfg["stairs_legacy_fraction"] = 0.20
        cfg["step_down_fraction"] = 0.25
        cfg["step_up_fraction"] = 0.25
        cfg["stairs_flat_fraction"] = 0.30
        mixed = StairsMixedLanes(cfg)
        self.assertIn("step_down", mixed.surfaces)
        self.assertIn("step_up", mixed.surfaces)
        self.assertIn("bars", mixed.surfaces)
        self.assertAlmostEqual(sum(mixed.surface_weights), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
