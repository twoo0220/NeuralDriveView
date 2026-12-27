import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from neuraldrive.depth_input import REFERENCE
from tools.drive import stabilize, trajectory


class TrajectoryTests(unittest.TestCase):
    @staticmethod
    def data(times, poses):
        frames = []
        for timestamp, (x, y, degrees) in zip(times, poses):
            angle = np.deg2rad(degrees)
            c, s = np.cos(angle), np.sin(angle)
            pose = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]])
            frames.append({REFERENCE: dict(timestamp=timestamp, pose=pose)})
        return SimpleNamespace(frames=frames, ego=lambda row: row["pose"])

    def test_local_midpoint_and_irregular_timestamps(self):
        data = self.data([0, 1_000_000, 1_450_000, 2_000_000],
                         [(1, 1, 0), (20, 8, 90), (20, 11, 90), (20, 11, 180)])
        poses = trajectory(data, 2, 4)
        np.testing.assert_allclose(poses, [[0, 0, 0, 0], [.45, 3, 0, 0],
                                           [1, 1.62, 1.38, np.pi/2]], atol=1e-8)

    def test_heading_wrap(self):
        data = self.data([0, 500_000], [(0, 0, 179), (0, 0, -179)])
        self.assertAlmostEqual(trajectory(data, 1, 2)[1, 3], np.deg2rad(2))

    def test_invalid_timing(self):
        data = self.data([1, 1], [(0, 0, 0), (1, 0, 0)])
        with self.assertRaises(ValueError):
            trajectory(data, 1, 2)

    def test_smooth_manifest_and_camera_only_bit_order(self):
        data = self.data([0, 500_000], [(0, 0, 0), (1, 0, 0)])
        args = SimpleNamespace(root=None, scene="test", first=1, last=2, dynamic=True)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            dst = src/"out"
            manifest = "NDVDRIVE 1 1 2\n0 0 0 0\n0.5 1 0 0\n"
            (src/"drive.txt").write_text(manifest, encoding="ascii")
            payload = struct.pack("<4sIIII", b"NDVG", 2, 64, 12, 3) + bytes(12*64)
            for i in (1, 2):
                (src/f"{i}.ndvg").write_bytes(payload)
            with patch("tools.drive.Dataset", return_value=data), patch("tools.drive.TemporalFusion") as fusion:
                fusion.return_value.moving = np.array([1, 0, 1, 0, 0, 0, 0, 1, 1], bool)
                fusion.return_value.update.return_value = 0
                stabilize(args, src, dst)
            self.assertEqual((dst/"drive.txt").read_text(), manifest)
            self.assertEqual((dst/"smooth.txt").read_text().splitlines()[0], "NDVDRIVE 2 1 2")
            for i in (1, 2):
                self.assertEqual((dst/f"{i}.motion").read_bytes(), bytes([0x85, 1]))
                self.assertEqual((dst/f"{i}.ndvg").read_bytes(), payload)
