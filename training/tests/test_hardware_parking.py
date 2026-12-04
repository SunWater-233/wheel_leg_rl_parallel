import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from eval.hardware_parking import WHEEL_RADIUS_M, compare_rl_runs, load_host_rl_run


class HardwareParkingTest(unittest.TestCase):
    def test_paired_scores_use_calibrated_direction_and_active_host_intervals(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            meta = {
                "dry_run": False,
                "gain_scale": 1.0,
                "calibration": {"policy_to_firmware_index": [0, 2, 1, 3, 4, 5], "joint_sign": [1.0] * 6},
            }
            (path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            count = 5000
            t = np.arange(count) * 0.002
            seq = np.arange(count)
            motor_vel = np.zeros((count, 6))
            motor_vel[:, 4:] = 1.0
            gyro = np.zeros((count, 3))
            gyro[:, 1] = 0.04 * np.sin(2 * np.pi * 7.0 * t)
            np.savez(
                path / "obs_500hz.npz", seq=seq, mcu_ms=2 * seq, chassis_mode=np.full(count, 3),
                fault_flags=np.zeros(count), rl_flags=np.ones(count), gyro=gyro, motor_vel=motor_vel,
                setpoints=np.tile((0.0, 0.0, 0.0, 0.20), (count, 1)), leg_height=np.full((count, 2), 0.20),
            )
            np.savez(path / "dataset.npz", obs_seq=seq[::10], rl_active_mask=t[::10] >= 4.0)
            report = compare_rl_runs((path, path))
            window, = report["runs"]["baseline"]["windows"]
            self.assertAlmostEqual(window["start_s"], 5.0)
            self.assertAlmostEqual(window["wheel_speed_4s_rms_m_s"], WHEEL_RADIUS_M)
            self.assertAlmostEqual(window["pitch_rate_4s_6_8hz_rms_rad_s"], 0.04 / np.sqrt(2))
            self.assertEqual(report["runs"]["baseline"], report["runs"]["candidate"])
            self.assertTrue(report["same_logged_control_settings"])

            meta["dry_run"] = True
            (path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "live RL"):
                load_host_rl_run(path)


if __name__ == "__main__":
    unittest.main()
