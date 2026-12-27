"""Sensor selection tests, independent of nuScenes downloads and CUDA."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from neuraldrive.dataset import CHANNELS
from neuraldrive.depth_input import REFERENCE, LidarUnavailable, resolve_depth
from neuraldrive.geometry import Dataset, camera_points


class DepthInputTests(unittest.TestCase):
    def setUp(self):
        self.frame = {n: dict(timestamp=1_000_000, width=160, height=2) for n in CHANNELS}
        self.frame["LIDAR_TOP"] = dict(timestamp=1_000_000)
        self.maps = {n: np.ones((2, 160), np.float32) for n in CHANNELS}
        # 80 calibration samples at 2m, 80 evaluation samples at 3m.
        z = np.repeat([2., 3.], 80)
        self.scan = np.column_stack([np.arange(160)*z, np.zeros(160), z])
        self.data = Mock()
        self.data.cloud.return_value = self.scan
        self.data.camera.return_value = np.eye(4), np.eye(3)

    def test_camera_ignores_available_scan(self):
        results = resolve_depth(self.data, self.frame, self.maps, "camera")
        self.data.cloud.assert_not_called()
        for name, result in results.items():
            self.assertFalse(result.lidar_corrected)
            np.testing.assert_array_equal(result.meters, self.maps[name])

    def test_scale_uses_calibration_subset_only(self):
        results = resolve_depth(self.data, self.frame, self.maps)
        self.data.cloud.assert_called_once()
        for result in results.values():
            self.assertTrue(result.lidar_corrected)
            self.assertEqual(result.scale, 2.)
            self.assertTrue((result.meters == 2.).all())
        self.assertTrue((self.maps["CAM_FRONT"] == 1.).all())

    def test_per_camera_skew_and_strict_mode(self):
        self.frame["CAM_BACK"]["timestamp"] += 100_001
        results = resolve_depth(self.data, self.frame, self.maps)
        self.assertEqual([n for n, r in results.items() if not r.lidar_corrected], ["CAM_BACK"])
        with self.assertRaisesRegex(LidarUnavailable, "CAM_BACK"):
            resolve_depth(self.data, self.frame, self.maps, "lidar")

    def test_scan_dropout_and_recovery(self):
        self.data.cloud.side_effect = [self.scan, FileNotFoundError(), self.scan]
        scales = [resolve_depth(self.data, self.frame, self.maps)["CAM_FRONT"].scale for _ in range(3)]
        self.assertEqual(scales, [2., 1., 2.])

    def test_bad_scan(self):
        for scan in (self.scan[:3], self.scan[:0], np.full((10, 3), np.nan)):
            self.data.cloud.return_value = scan
            results = resolve_depth(self.data, self.frame, self.maps)
            self.assertTrue(all(not r.lidar_corrected for r in results.values()))
            with self.assertRaises(LidarUnavailable):
                resolve_depth(self.data, self.frame, self.maps, "lidar")

    def test_bad_camera_depth_never_falls_back(self):
        self.maps["CAM_FRONT"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid DA3"):
            resolve_depth(self.data, self.frame, self.maps)

    def test_dataset_without_lidar_metadata(self):
        self.frame.pop("LIDAR_TOP")
        pose = dict(rotation=[1, 0, 0, 0], translation=[0, 0, 0])
        tables = {
            "scene": [dict(name="demo", token="scene")],
            "sample": [dict(scene_token="scene", timestamp=1, token="sample")],
            "sensor": [dict(token=n, channel=n) for n in CHANNELS],
            "ego_pose": [dict(token="pose", **pose)],
            "calibrated_sensor": [dict(token=n, sensor_token=n, camera_intrinsic=np.eye(3).tolist(),
                                       **pose) for n in CHANNELS],
            "sample_data": [dict(sample_token="sample", calibrated_sensor_token=n, is_key_frame=True,
                                 ego_pose_token="pose", **self.frame[n]) for n in CHANNELS],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = root/"v1.0-mini"
            metadata.mkdir()
            for key, rows in tables.items():
                (metadata/f"{key}.json").write_text(json.dumps(rows), encoding="utf8")
            data = Dataset(root, "demo", require_lidar=False)
            frame = data.frames[0]
            results = resolve_depth(data, frame, self.maps)
            self.assertTrue(all(not r.lidar_corrected for r in results.values()))
            with self.assertRaises(LidarUnavailable):
                resolve_depth(data, frame, self.maps, "lidar")
            xyz, _, _ = camera_points(data, frame, REFERENCE, np.zeros((2, 160, 3), np.uint8),
                                      results[REFERENCE].meters, 1., 1, None, reference=REFERENCE)
            np.testing.assert_array_equal(xyz[0], [0, 0, 1])


if __name__ == "__main__":
    unittest.main()
