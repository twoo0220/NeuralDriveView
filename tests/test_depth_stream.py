from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from neuraldrive.dataset import GRID
from neuraldrive.small import prepare
from neuraldrive.stream import CameraBatch, CameraReplay, DepthStream


def batch(index):
    return CameraBatch("test", index, {}, {"image": index}, {}, {"pose": index}, 0., 0., 0.)


class DepthStreamTests(TestCase):
    def setUp(self):
        with patch("neuraldrive.stream.load_camera_streams", return_value=({n: [] for n in GRID}, {}, {})):
            self.replay = CameraReplay(Path("."), "test")

    def test_pending_input_and_nonblocking_output(self):
        started, release = Event(), Event()

        def produce(pool):
            self.replay.output.publish(batch(1))
            if not started.wait(3):
                raise TimeoutError("Inference did not start")
            self.replay.output.publish(batch(2))
            self.replay.output.publish(batch(3))

        def predict(images, cameras):
            started.set()
            if not release.wait(3):
                raise TimeoutError("Prediction held too long")
            return images["image"], cameras["pose"]

        self.replay._play = produce
        done = []
        with DepthStream(self.replay, predict, on_ready=done.append) as stream:
            try:
                self.assertTrue(started.wait(3))
                self.replay.worker.join(3)
                self.assertFalse(self.replay.worker.is_alive())
                self.assertIsNone(stream.output.poll())
                self.assertEqual(self.replay.output.replaced, 1)
            finally:
                release.set()
            stream.worker.join(3)
            self.assertFalse(stream.worker.is_alive())
            self.assertEqual([r.source.index for r in done], [1, 3])
            self.assertEqual([r.maps for r in done], [(1, 1), (3, 3)])
            self.assertTrue(all(r.started <= r.ready for r in done))
            self.assertEqual(stream.output.replaced, 1)
            self.assertIs(stream.output.poll(), done[-1])
            with self.assertRaises(StopIteration):
                stream.output.poll()

    def test_predict_failure_stops_replay(self):
        def produce(pool):
            self.replay.output.publish(batch(1))
            self.replay.stop.wait(3)

        self.replay._play = produce
        with self.assertRaisesRegex(ValueError, "bad depth"):
            with DepthStream(self.replay, Mock(side_effect=ValueError("bad depth"))) as stream:
                list(stream)
        self.assertFalse(self.replay.worker.is_alive())
        self.assertFalse(stream.worker.is_alive())

    def test_camera_failure_reaches_depth_consumer(self):
        self.replay._play = Mock(side_effect=OSError("bad frame"))
        predict = Mock()
        with self.assertRaisesRegex(OSError, "bad frame"):
            with DepthStream(self.replay, predict) as stream:
                list(stream)
        predict.assert_not_called()

    def test_early_exit_while_waiting_for_camera(self):
        self.replay._play = lambda pool: self.replay.stop.wait(3)
        with DepthStream(self.replay, Mock()) as stream:
            self.assertIsNone(stream.output.poll())
        self.assertFalse(self.replay.worker.is_alive())
        self.assertFalse(stream.worker.is_alive())

    def test_preprocessing_geometry_and_order(self):
        images, cameras = {}, {}
        for i, name in enumerate(GRID):
            images[name] = np.broadcast_to(np.array([10, 20, i], np.uint8), (900, 1600, 3))
            pose = np.eye(4)
            pose[0, 3] = i
            cameras[name] = pose, np.array([[1000, 0, 800], [0, 900, 450], [0, 0, 1]])
        rgb, poses, k = prepare(images, cameras)
        with ThreadPoolExecutor(max_workers=3) as pool:
            parallel, _, _ = prepare(images, cameras, pool)
        np.testing.assert_array_equal(parallel, rgb)
        self.assertEqual(rgb.shape, (6, 196, 336, 3))
        for i, name in enumerate(GRID):
            np.testing.assert_array_equal(rgb[i, 0, 0], [i, 20, 10])
            np.testing.assert_allclose(k[i], [[210, 0, 168], [0, 196, 98], [0, 0, 1]], atol=2e-5)
            self.assertEqual(poses[i, 0, 3], i)
            self.assertEqual(cameras[name][1][0, 2], 800)
        images[GRID[0]] = images[GRID[0]][:450]
        with self.assertRaisesRegex(ValueError, "1600x900"):
            prepare(images, cameras)
