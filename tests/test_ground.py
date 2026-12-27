"""Check road evidence, time boundaries and the layered NDVG layout."""
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from neuraldrive.dataset import CHANNELS
from neuraldrive.depth_input import REFERENCE
from neuraldrive.gaussian import export_gaussians
from neuraldrive.ground import _consensus, _observe, ground_samples


class GroundTests(unittest.TestCase):
    def test_motion_and_colour_support(self):
        # Three cells. Only the first has two consistent, distinct observations.
        observations = [
            (np.array([[c]*3, [20]*3, [c]*3], np.uint8),
             np.array([q, q if i == 0 else 0, q]), np.full(3, i))
            for i, (c, q) in enumerate([(40, .1), (48, .2), (180, .3)])]
        observations[1][0][2] = 110
        pts = np.array([[0., 0], [1., 0], [2., 0]])
        ids, bgr, times, weight = _consensus(observations, pts)
        np.testing.assert_array_equal(ids, [0])
        np.testing.assert_array_equal(bgr, [[48]*3])
        np.testing.assert_array_equal(times, [1])
        np.testing.assert_allclose(weight, [.65])
        self.assertFalse(len(_consensus(observations, pts*.1)[0]))

    def test_previous_camera_projection_and_timestamps(self):
        data = Mock(root=Path("."))
        ext = np.eye(4)
        ext[:3, 3] = [1., 2., 2.]
        data.camera.return_value = ext, np.diag([10., 10., 1.])
        target = dict(timestamp=6_000_000)
        prior = {n: dict(timestamp=6_000_001, width=32, height=32, filename="unused") for n in CHANNELS}
        prior[REFERENCE]["timestamp"] = 5_000_000
        prior["CAM_BACK"]["timestamp"] = 900_000
        image = np.zeros((32, 32, 3), np.uint8)
        image[15, 10] = [123, 45, 67]
        with patch("neuraldrive.ground.cv.imread", return_value=image):
            bgr, quality, time = _observe(data, target, prior, np.array([[1., 1., 1.], [9., 1., 1.]],
                                                                     np.float32), 0)
        data.camera.assert_called_once_with(target, prior[REFERENCE])
        np.testing.assert_array_equal(bgr[0], [123, 45, 67])
        self.assertGreater(quality[0], 0)
        self.assertEqual(quality[1], 0)
        self.assertEqual(time[0], 5.)

    def test_no_history_wraparound(self):
        frames = [{REFERENCE: dict(token=i, timestamp=i*500_000)} for i in range(10)]
        data = Mock(frames=frames)
        for frame in frames[:2]:
            self.assertIsNone(ground_samples(data, frame, 8, 0, 1.38))
        data.camera.assert_not_called()

    def test_ground_prefix_and_fallback(self):
        frame = {n: dict(timestamp=1, filename="unused") for n in CHANNELS}
        data = Mock(frames=[frame], root=Path("."))
        current = np.ones((2, 16), "<f4")
        ground = np.zeros((3, 16), "<f4")
        with TemporaryDirectory() as temp, patch("neuraldrive.gaussian.cv.imread"), \
                patch("neuraldrive.gaussian.camera_gaussians", return_value=current):
            path = Path(temp)/"ground.ndvg"
            for prefix in (ground, ground[:0]):
                with patch("neuraldrive.gaussian.ground_gaussians", return_value=prefix):
                    count = export_gaussians(path, data, frame, frame, ground_history=8)
                self.assertEqual(count, 12+len(prefix))
                raw = path.read_bytes()
                self.assertEqual(struct.unpack("<4sIIII", raw[:20]), (b"NDVG", 2, 64, count, len(prefix)))
                self.assertEqual(raw[20:], prefix.tobytes()+current.tobytes()*6)
