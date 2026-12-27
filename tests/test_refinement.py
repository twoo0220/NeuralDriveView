"""Synthetic depth edges, separation of LiDAR holdouts and Gaussian footprints."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from neuraldrive.dataset import CHANNELS
from neuraldrive.depth_input import DepthResult, REFERENCE, resolve_depth
from neuraldrive.gaussian import camera_gaussians
from neuraldrive.refinement import guided_depth, local_scale


class RefinementTests(unittest.TestCase):
    def setUp(self):
        self.z = np.full((64, 96), 10., np.float32)
        self.image = np.zeros((*self.z.shape, 3), np.uint8)
        self.frame = {n: dict(height=64, width=96, filename="camera.png", timestamp=0)
                      for n in CHANNELS}
        self.data = Mock(root=Path("."))
        self.data.camera.return_value = np.eye(4), np.diag([100., 100., 1.])

    def test_snap_requires_color_evidence(self):
        self.z[:, 48:] = 16.
        self.z[:, 46:50] = 13.
        original = self.z.copy()
        ambiguous = guided_depth(self.z, self.image)
        self.image[:, 48:] = 255
        refined = guided_depth(self.z, self.image)
        np.testing.assert_array_equal(self.z, original)
        np.testing.assert_allclose(ambiguous[:, 46:50], 13., atol=1e-5)
        np.testing.assert_allclose(refined[:, :48], 10., atol=1e-5)
        np.testing.assert_allclose(refined[:, 48:], 16., atol=1e-5)
        self.z[:, 50:] = 40.
        conservative = guided_depth(self.z, self.image)
        np.testing.assert_allclose(conservative[:, 46:50], 13., atol=1e-5)

    def test_local_residual_needs_support_and_stays_in_layer(self):
        self.z[:, 48:] = 30
        y, x = np.mgrid[16:48:2, 16:48:2]
        xy = np.column_stack((x.ravel(), y.ravel()))
        ref = np.full(len(xy), 14.)
        np.testing.assert_array_equal(local_scale(self.z, xy[:3], ref[:3]), self.z)
        np.testing.assert_array_equal(local_scale(self.z, xy, ref*10), self.z)
        corrected = local_scale(self.z, xy, ref)
        self.assertGreater(corrected[32, 32], 11.)
        self.assertLessEqual(corrected[32, 32], 10*np.exp(.18)+1e-5)
        np.testing.assert_allclose(corrected[:, 48:], 30.)

    @patch("neuraldrive.depth_input.cv.imread")
    def test_camera_only_skips_lidar_and_removes_sky(self, read):
        read.return_value = self.image
        sky = np.zeros_like(self.z, bool)
        sky[:16] = True
        results = resolve_depth(self.data, self.frame, dict.fromkeys(CHANNELS, self.z),
                                "camera", refine=True, sky_masks={REFERENCE: sky})
        self.data.cloud.assert_not_called()
        result = results[REFERENCE]
        self.assertTrue(result.refined)
        self.assertTrue((result.confidence[:16] == 0).all())
        records = camera_gaussians(self.data, self.frame, REFERENCE, self.image, result, 6, 0.)
        self.assertTrue((records[:, 1] >= 1.6).all())

    @patch("neuraldrive.depth_input.lidar_samples")
    @patch("neuraldrive.depth_input.cv.imread")
    def test_held_out_lidar_cannot_change_map(self, read, samples):
        read.return_value = self.image
        self.frame["LIDAR_TOP"] = dict(timestamp=0)
        self.data.cloud.return_value = np.ones((1, 3))
        xy = np.column_stack((np.arange(64), np.arange(64)))
        test = np.arange(64) % 2 == 1
        ref = np.full(64, 10.)
        samples.return_value = ref, ref.copy(), test, xy

        def run():
            return resolve_depth(self.data, self.frame, dict.fromkeys(CHANNELS, self.z),
                                 "lidar", refine=True)[REFERENCE]

        a = run()
        ref[test] = 13.
        b = run()
        np.testing.assert_array_equal(a.meters, b.meters)
        np.testing.assert_array_equal(a.confidence, b.confidence)

    def test_detail_subdivision_is_disjoint_and_bounded(self):
        def records():
            result = DepthResult(self.z, 1., False, "", np.ones_like(self.z), refined=True)
            return camera_gaussians(self.data, self.frame, REFERENCE, self.image, result, 6, 0.)

        base = records()
        self.z[:, 48:] = 30.
        self.image[:, 48:] = 255
        dense = records()
        self.assertGreater(len(dense), len(base))
        self.assertEqual(len(np.unique(dense[:, :3], axis=0)), len(dense))
        self.assertTrue(np.isfinite(dense).all())
        self.assertTrue((dense[:, 8] <= dense[:, 9]*6+1e-6).all())
        self.assertTrue((dense[:, 8] <= .6).all())
        np.testing.assert_allclose(np.linalg.norm(dense[:, 4:8], axis=1), 1., atol=1e-5)
