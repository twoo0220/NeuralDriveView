import ctypes as ct
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from neuraldrive.dataset import GRID
from neuraldrive.live_ground import RoadHistory
from neuraldrive.live_source import DepthSource, Frame, calibration, fill_frame, temporal_pose


def observation(index, x, scene="a", lag=50000):
    pose = np.eye(4)
    pose[:2, 3] = [4000+x, 5000.]
    frame = {n: {"timestamp": index*200000-(0 if n=="CAM_FRONT" else lag)} for n in GRID}
    ext = np.eye(4)
    ext[0, 3] = -1.
    cameras = {n: (ext, None) for n in GRID}
    batch = SimpleNamespace(index=index, scene=scene, frame=frame, poses={"CAM_FRONT": pose},
                            cameras=cameras)
    maps = SimpleNamespace(depth=index, rgb=index, intrinsics=np.stack([np.diag([2., 3., 1.])]*6))
    return SimpleNamespace(source=batch, maps=maps)


class RoadTests(TestCase):
    def test_pose_projection_and_limit(self):
        history = RoadHistory(2)
        self.assertFalse(history.update(observation(1, 0), 0))
        history.update(observation(2, 1), 0)
        current = observation(3, 2)
        current.source.poses["CAM_FRONT"][:2, :2] = [[0, -1], [1, 0]]
        prior = history.update(current, 0)
        self.assertEqual([v.depth for v, _ in prior], [2, 1])
        self.assertEqual([v.depth for v in history.views], [3, 2])
        np.testing.assert_allclose(prior[1][1][0], [0,-2,2, 3,0,0, 0,0,0, .15])
        self.assertAlmostEqual(prior[1][1][1, 9], .2)

    def test_stops_and_overlapping_exposures(self):
        history = RoadHistory()
        history.update(observation(1, 0), 0)
        self.assertFalse(history.update(observation(2, 1, lag=200000), 0))
        for i in range(3, 7):
            history.update(observation(i, .4), 0)
        self.assertEqual(len(history.views), 1)
        history.update(observation(7, 1), 0)
        history.update(observation(8, 0), 0)
        self.assertEqual(len(history.views), 2)

    def test_expiry_and_reset(self):
        history = RoadHistory()
        for i in range(1, 26):
            history.update(observation(i, 0), 0)
        self.assertFalse(history.update(observation(26, 1), 0))
        self.assertFalse(history.update(observation(31, 2), 0))
        self.assertFalse(history.update(observation(32, 3, "b"), 0))
        self.assertFalse(history.update(observation(32, 4, "b"), 0))
        self.assertFalse(history.update(observation(30, 5, "b"), 0))
        self.assertFalse(RoadHistory(0).update(observation(1, 0), 0))
        with self.assertRaises(ValueError):
            RoadHistory(1)


class LiveTests(TestCase):
    def test_python_replay_rejects_native_only_backend(self):
        with self.assertRaisesRegex(ValueError, "native demo"):
            DepthSource(MagicMock(), 12, True, backend="tensorrt")

    @patch("neuraldrive.live_source.torch.cuda.current_device", return_value=0)
    @patch("neuraldrive.live_source.SmallDepth")
    @patch("neuraldrive.live_source.CameraReplay")
    @patch("neuraldrive.live_source.DepthStream")
    def test_restarting_same_scene_drops_history_and_joins_workers(self, streams, replay, model, device):
        replay.return_value.events = [(0, "CAM_FRONT", 0)]
        first, second = MagicMock(), MagicMock()
        streams.side_effect = [first, second]
        source = DepthSource(MagicMock(), 12, True)
        self.addCleanup(source.close)
        source.start("a")
        old_history = source.history
        source.current = observation(4, 1)
        source.start("a")
        first.__exit__.assert_called_once()
        self.assertIsNone(source.current)
        self.assertIsNot(source.history, old_history)
        self.assertIs(source.stream, second.__enter__.return_value)
        model.return_value.warmup.assert_called_once()
        source.stop()
        second.__exit__.assert_called_once()

    def test_abi_and_rigid_inverse(self):
        self.assertEqual(ct.sizeof(Frame), 3560)
        self.assertEqual(Frame.cameras.offset, 16)
        self.assertEqual(Frame.index.offset, 424)
        self.assertEqual(Frame.history_count.offset, 428)
        self.assertEqual(Frame.history.offset, 432)
        self.assertEqual(Frame.previous_index.offset, 3504)
        self.assertEqual(Frame.to_previous.offset, 3508)
        self.assertEqual(GRID[4], "CAM_BACK")
        cameras, frame = {}, {}
        k = np.array([[210., 0, 168], [0, 201., 98], [0, 0, 1]])
        for i, name in enumerate(GRID):
            matrix = np.array([[0, -1, 0, i], [1, 0, 0, 2], [0, 0, 1, 1], [0, 0, 0, 1.]])
            cameras[name] = (matrix, k)
            frame[name] = {"timestamp": 50+i*100000}
        batch = SimpleNamespace(cameras=cameras, frame=frame)
        data = calibration(batch, np.stack([k]*6), 50)
        for i, name in enumerate(GRID):
            np.testing.assert_allclose(data[i, :12].reshape(3, 4), np.linalg.inv(cameras[name][0])[:3])
            np.testing.assert_allclose(data[i, 12:], [210, 201, 168, 98, i*.1])
        with self.assertRaisesRegex(ValueError, "timestamp"):
            calibration(batch, np.stack([k]*6), 51)

    def test_temporal_transform_uses_axle_midpoint(self):
        frame = Frame()
        before = observation(1, 0).source
        now = observation(2, 1).source
        now.poses["CAM_FRONT"][:2, :2] = [[0, -1], [1, 0]]
        temporal_pose(frame, now, before)
        self.assertEqual(frame.previous_index, 1)
        np.testing.assert_allclose(np.array(frame.to_previous).reshape(3, 4),
                                   [[0, -1, 0, -.38], [1, 0, 0, 1.38], [0, 0, 1, 0]])
        np.testing.assert_allclose(now.poses["CAM_FRONT"][:3, 3], [4001, 5000, 0])

    def test_temporal_reset(self):
        frame = Frame()
        before = observation(2, 0).source
        for current in (observation(3, 1, "b"), observation(4, 2), observation(2, 3), observation(1, 0)):
            frame.previous_index = 2
            temporal_pose(frame, current.source, before)
            self.assertEqual(frame.previous_index, 0)
        temporal_pose(frame, observation(3, 1).source, None)
        self.assertEqual(frame.previous_index, 0)

    def test_cpu_tensor_rejected_before_export(self):
        maps = SimpleNamespace(depth=torch.zeros(1), rgb=torch.zeros(1))
        with self.assertRaisesRegex(ValueError, "CUDA tensor"):
            fill_frame(Frame(), SimpleNamespace(maps=maps), 0, 0)
