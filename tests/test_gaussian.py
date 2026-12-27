"""Depth-to-Gaussian geometry and the Python/C++ file boundary."""
from pathlib import Path
from tempfile import TemporaryDirectory
import struct
import unittest
from unittest.mock import Mock

import cv2 as cv
import numpy as np

from neuraldrive.dataset import CHANNELS
from neuraldrive.depth_input import DepthResult, REFERENCE
from neuraldrive.gaussian import camera_gaussians, export_gaussians
from neuraldrive.geometry import rotation


class GaussianTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((9, 9, 3), [0, 128, 255], np.uint8)
        self.frame = {name: dict(timestamp=2_000_000+i*1000, filename="test.png")
                      for i, name in enumerate(CHANNELS)}
        self.data = Mock()
        self.data.frames = [{n: dict(timestamp=1_000_000) for n in CHANNELS}, self.frame]
        self.k = np.array([[100., 0, 3], [0, 200., 3], [0, 0, 1]])
        self.ext = np.eye(4)
        self.ext[:3, 3] = [-5, 0, 0]
        self.data.camera.return_value = self.ext, self.k
        self.depth = DepthResult(np.full((9, 9), 10, np.float32), 2., True, "",
                                 np.full((9, 9), .75, np.float32))

    def test_file_layout_and_coordinates(self):
        with TemporaryDirectory() as temp:
            self.data.root = Path(temp)
            self.assertTrue(cv.imwrite(str(self.data.root/"test.png"), self.image))
            path = self.data.root/"test.ndvg"
            count = export_gaussians(path, self.data, self.frame, dict.fromkeys(CHANNELS, self.depth), 3)
            raw = path.read_bytes()
        self.assertEqual(count, 54)
        self.assertEqual(struct.unpack("<4sIII", raw[:16]), (b"NDVG", 1, 64, 54))
        records = np.frombuffer(raw, "<f4", offset=16).reshape(6, 9, 16)
        self.data.camera.assert_called_with(self.frame[REFERENCE], self.frame[CHANNELS[-1]])
        center = records[0, 4]
        # Scale already included in metres. Only one rear axle -> midpoint shift.
        np.testing.assert_allclose(center[:3], [3.62, 0, 10], atol=1e-6)
        np.testing.assert_allclose(center[8:12], [.255, .1275, .02805, .75], atol=1e-6)
        np.testing.assert_allclose(center[12:15], [1., .21586, 0.], atol=1e-6)
        np.testing.assert_allclose(records[:, 0, 15], 1+np.arange(6)*.001)

    def test_rotated_surface_and_half_turn(self):
        for q in ([0, 1, 0, 0], [.3, -.7, .4, .8], [0, 0, 1, 1]):
            expected = rotation(q)
            self.ext[:3, :3] = expected.T
            records = camera_gaussians(self.data, self.frame, REFERENCE, self.image, self.depth, 3, 0)
            xyzw = records[4, 4:8]
            self.assertAlmostEqual(np.linalg.norm(xyzw), 1., places=5)
            np.testing.assert_allclose(rotation(np.roll(xyzw, 1)), expected, atol=1e-5)

    def test_depth_jump_does_not_stretch_flat_surface(self):
        self.depth.meters[:, 6:] = 50
        self.depth.confidence[0, 0] = 0
        records = camera_gaussians(self.data, self.frame, REFERENCE, self.image, self.depth, 3, 0)
        self.assertEqual(len(records), 8)
        near = records[records[:, 2] == 10]
        np.testing.assert_allclose(near[:, 8], .255, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
