import unittest
from types import SimpleNamespace

import numpy as np

from neuraldrive.dataset import CHANNELS
from neuraldrive.gaussian import HALF_WHEELBASE
from neuraldrive.temporal import TemporalFusion


def sample(seconds, z=10., color=.25, x=0.):
    row = [x, 0, z, .96, 0, 0, 0, 1, .1, .08, .04, .85, color, color, color, seconds]
    return np.array([row], np.float32)


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.frames = [
            {name: dict(timestamp=t+j*1000, width=128, height=128, pose=np.eye(4))
             for j, name in enumerate(CHANNELS)}
            for t in (0, 500_000, 1_000_000, 2_000_000)
        ]
        k = np.array([[100., 0, 64], [0, 100., 64], [0, 0, 1.]])
        self.data = SimpleNamespace(frames=self.frames, ego=lambda row: row["pose"],
                                    camera=lambda ref, row: (np.eye(4), k))
        self.fusion = TemporalFusion(self.data)

    def test_history_and_confirmation(self):
        prior = sample(0)
        self.assertEqual(self.fusion.update(0, prior), 0)
        prior.fill(0)  # The caller can reuse its buffer.
        now = sample(.5, 10.06, .30)
        self.assertEqual(self.fusion.update(1, now), 1)
        self.assertTrue(.25 < now[0, 12] < .30)
        np.testing.assert_array_equal(now[:, :12], sample(.5, 10.06)[:, :12])
        end = sample(1, 10.12, .30)
        self.assertEqual(self.fusion.update(2, end), 1)
        self.assertTrue(10.06 < end[0, 2] < 10.12)
        self.assertLess(end[0, 12], .30)
        np.testing.assert_array_equal(end[:, 3:12], sample(1)[:, 3:12])
        self.assertEqual(end[0, 15], 1)

    def test_pose_and_midpoint(self):
        # The vehicle turns 180 degrees about its rear axle.
        self.frames[1][CHANNELS[0]]["pose"][:2, :2] = -np.eye(2)
        self.fusion.update(0, sample(0, x=2))
        now = sample(.5, x=-2-2*HALF_WHEELBASE, color=.28)
        self.assertEqual(self.fusion.update(1, now), 1)

    def test_occlusion_colour_confidence_and_orientation(self):
        weak = sample(0)
        weak[:, 11] = .1
        edge = sample(0)
        edge[:, 4:8] = [0, np.sqrt(.5), 0, np.sqrt(.5)]
        # Place a nearer surface on the same camera ray in midpoint coordinates.
        hidden = np.vstack((sample(0), sample(0, z=6., x=-.4*HALF_WHEELBASE)))
        for old in (weak, edge, hidden, sample(0, color=.95), sample(0, z=20.)):
            self.fusion.update(0, old)
            now = sample(.5, color=.30)
            self.assertEqual(self.fusion.update(1, now), 0)
            np.testing.assert_array_equal(now, sample(.5, color=.30))

    def test_gap_seek_and_new_scene(self):
        self.fusion.update(0, sample(0))
        self.assertEqual(self.fusion.update(2, sample(1)), 0)
        self.assertEqual(self.fusion.update(3, sample(2)), 0)
        self.assertEqual(self.fusion.update(0, sample(0)), 0)
        self.assertEqual(TemporalFusion(self.data).update(1, sample(.5)), 0)
        with self.assertRaises(ValueError):
            self.fusion.update(1, sample(0))

    def test_overlapping_capture_windows(self):
        self.frames[0][CHANNELS[-1]]["timestamp"] = 501_000
        self.fusion.update(0, sample(0))
        self.assertEqual(self.fusion.update(1, sample(.5)), 0)

    @staticmethod
    def wall(seconds, color=.25):
        # A textured patch can cross an otherwise unchanged plane. The
        # centre stays similar enough to pass the individual sample test.
        y, x = np.mgrid[:21, :21].reshape(2, -1)
        points = np.repeat(sample(seconds, z=3.5, color=color), len(x), axis=0)
        points[:, 0] = (6*x+3-64)*.035-HALF_WHEELBASE
        points[:, 1] = (6*y+3-64)*.035
        return points

    def test_motion_preserves_current_and_rejects_moving_history(self):
        fusion = TemporalFusion(self.data, dynamic=True)
        first = self.wall(0)
        second = self.wall(.5, .28)
        center = 10*21+10
        second.reshape(21, 21, 16)[7:14, 7:14, 12:15] = .9
        second[center, 12:15] = .28
        observed = second.copy()
        fusion.update(0, first)
        fusion.update(1, second)
        self.assertTrue(fusion.moving[center])
        np.testing.assert_array_equal(second[fusion.moving], observed[fusion.moving])
        self.assertFalse(fusion.moving[0])
        self.assertLess(second[0, 12], .28)
        third = observed.copy()
        third[:, 15] = 1.
        third[center, 12:15] = .29
        fusion.update(2, third)
        self.assertFalse(fusion.moving.any())
        self.assertFalse(fusion.confirmed[center])
        self.assertEqual(third[center, 12], np.float32(.29))
        # Rewinding clears both the motion mask and the fusion history.
        fusion.update(0, first)
        self.assertFalse(fusion.moving.any() or fusion.confirmed.any())

    def test_isolated_change_and_missing_data_do_not_seed_motion(self):
        fusion = TemporalFusion(self.data, dynamic=True)
        prior = self.wall(0)
        prior[0, 12:15] = .95
        fusion.update(0, prior[:100])
        fusion.update(1, self.wall(.5))
        self.assertFalse(fusion.moving.any())

    def test_appearing_and_vacated_surfaces(self):
        # The colour change alone is below the strong appearance threshold.
        # Moving the patch along camera rays changes its depth at fixed pixels.
        fusion = TemporalFusion(self.data, dynamic=True)
        empty = self.wall(0)
        patch = self.wall(.5)
        block = patch.reshape(21, 21, 16)[7:14, 7:14]
        block[:, :, :3] *= .75
        block[:, :, 0] -= .25*HALF_WHEELBASE
        block[:, :, 12:15] = .4
        fusion.update(0, empty)
        fusion.update(1, patch)
        self.assertTrue(fusion.moving[10*21+10])
        fusion.update(2, self.wall(1.))
        self.assertTrue(fusion.moving[10*21+10])
