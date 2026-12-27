import unittest

import numpy as np

from neuraldrive.dataset import CHANNELS
from neuraldrive.depth_input import DepthResult
from neuraldrive.multiview import align_views


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = "CAM_FRONT", "CAM_FRONT_LEFT"
        self.frame, self.cameras, self.results, self.images = {}, {}, {}, {}
        for i, name in enumerate(CHANNELS):
            # Only the two front cameras have overlapping acquisition times.
            self.frame[name] = {"timestamp": max(0, i-1)*100_000}
            k = np.array([[40., 0, 20], [0, 40., 18], [0, 0, 1]])
            self.cameras[name] = np.eye(4), k
            depth = np.full((37, 41), 10.6 if name == self.b else 10., np.float32)
            self.results[name] = DepthResult(depth, 1., False, "", np.ones_like(depth), True)
            self.images[name] = np.full((*depth.shape, 3), 150 if name == self.b else 90, np.uint8)

    def align(self):
        return align_views(self.frame, self.cameras, self.results, self.images)

    def assert_unchanged(self, names):
        results, images = self.align()
        for name in names:
            np.testing.assert_array_equal(results[name].meters, self.results[name].meters)
            np.testing.assert_array_equal(images[name], self.images[name])

    def test_bilateral_update_and_input_preservation(self):
        results, images = self.align()
        a, b = (results[n].meters[16, 16] for n in (self.a, self.b))
        self.assertTrue(10 < a <= b+.001 and b < 10.6)
        self.assertLess(abs(int(images[self.a][0, 0, 0])-int(images[self.b][0, 0, 0])), 10)
        np.testing.assert_array_equal(self.results[self.a].meters, 10.)
        np.testing.assert_array_equal(self.images[self.b], 150)
        self.assert_unchanged(CHANNELS[2:])

    def test_translated_camera_same_plane(self):
        # A single surface has different Z in the two cameras.
        self.cameras[self.b][0][2, 3] = .6
        results, _ = self.align()
        for n in (self.a, self.b):
            np.testing.assert_allclose(results[n].meters, self.results[n].meters, atol=1e-6)

    def test_hidden_and_unreliable_samples(self):
        self.results[self.b].meters[:, :15] = 4
        self.results[self.b].confidence[:, 15:24] = 0
        results, _ = self.align()
        for n in (self.a, self.b):
            np.testing.assert_array_equal(results[n].meters[:, :24], self.results[n].meters[:, :24])
        self.assertGreater(results[self.a].meters[16, 31], 10.)

    def test_no_valid_overlap(self):
        self.results[self.b].confidence.fill(0)
        self.assert_unchanged(CHANNELS)
        self.results[self.b].confidence.fill(1)
        self.results[self.b].meters.fill(20)
        self.assert_unchanged(CHANNELS)

    def test_time_gap(self):
        self.frame[self.b]["timestamp"] = -50_001
        self.assert_unchanged(CHANNELS)

    def test_depth_change_limit_and_no_common_field_of_view(self):
        self.results[self.b].meters.fill(10.95)
        results, _ = self.align()
        self.assertAlmostEqual(results[self.a].meters[16, 16], 10.4, places=5)
        self.cameras[self.b][0][0, 3] = 15.
        self.assert_unchanged(CHANNELS)
