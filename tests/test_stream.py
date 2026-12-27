import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from neuraldrive.dataset import CHANNELS
from neuraldrive.stream import CameraReplay, Latest, REFERENCE, arrivals, select_frame


def metadata():
    streams, cal, poses = {}, {}, {}
    for name in CHANNELS:
        streams[name] = []
        cal[name] = dict(rotation=[1, 0, 0, 0], translation=[0, 0, 0], camera_intrinsic=np.eye(3))
        ticks = [0, 150_000] if name == "CAM_BACK" else [0, 100_000, 200_000]
        for stamp in ticks:
            poses[stamp] = dict(rotation=[1, 0, 0, 0], translation=[stamp/100_000, 0, 0])
            streams[name].append(dict(timestamp=stamp, ego_pose_token=stamp, calibrated_sensor_token=name,
                                      filename=f"{name}-{stamp}", width=4, height=2))
    return streams, cal, poses


class CameraReplayTests(unittest.TestCase):
    def test_equal_time_and_freshness(self):
        streams, _, _ = metadata()
        events = arrivals(streams)
        self.assertEqual(events[5], (0, REFERENCE, 0))
        latest = {}
        self.assertEqual(select_frame(latest, 100), (None, "incomplete"))
        for stamp, name, index in events:
            if stamp > 100_000:
                break
            latest[name] = streams[name][index]
        self.assertEqual(select_frame(latest, 99), (None, "stale"))
        frame, reason = select_frame(latest, 100)
        self.assertIsNone(reason)
        latest["CAM_BACK"] = streams["CAM_BACK"][1]
        self.assertEqual(frame["CAM_BACK"]["timestamp"], 0)
        with self.assertRaisesRegex(ValueError, "Future"):
            select_frame(latest, 100)

    def test_pending_only_and_drain_at_eof(self):
        feed = Latest()
        feed.publish(1)
        in_use = next(feed)
        for i in range(2, 11):
            feed.publish(i)
        feed.close()
        self.assertEqual(in_use, 1)
        self.assertEqual(list(feed), [10])
        self.assertEqual(feed.replaced, 8)

    @patch("neuraldrive.stream.load_camera_streams", side_effect=lambda *_: metadata())
    @patch("neuraldrive.stream.cv.imread", side_effect=lambda _: np.zeros((2, 4, 3), np.uint8))
    def test_reuse_pose_and_clock(self, read, load):
        replay = CameraReplay(Path("."), "example")
        batches = []
        now = 0.

        def advance(seconds):
            nonlocal now
            now += seconds

        # Capture at publication so OS scheduling cannot replace a batch
        # between assertions. Queue behaviour is tested independently.
        with patch("neuraldrive.stream.perf_counter", side_effect=lambda: now), \
                patch("neuraldrive.stream.sleep", side_effect=advance), \
                patch.object(replay.output, "publish", side_effect=batches.append):
            replay._produce()
        self.assertIsNone(replay.output.error)
        self.assertEqual([b.index for b in batches], [1, 2, 3])
        self.assertTrue(all(b.due <= b.supplied <= b.ready for b in batches))
        first, second, last = batches
        self.assertAlmostEqual(last.due-first.due, .2)
        self.assertEqual(read.call_count, 17)
        self.assertIs(first.images["CAM_BACK"], second.images["CAM_BACK"])
        self.assertFalse(first.images["CAM_BACK"].flags.writeable)
        self.assertEqual(second.ages_ms["CAM_BACK"], 100)
        self.assertEqual(last.ages_ms["CAM_BACK"], 50)
        self.assertEqual(last.cameras["CAM_BACK"][0][0, 3], .5)
        self.assertEqual(replay.skipped, dict(incomplete=0, stale=0, late=0))

    @patch("neuraldrive.stream.load_camera_streams", side_effect=lambda *_: metadata())
    @patch("neuraldrive.stream.cv.imread", side_effect=lambda _: np.zeros((2, 4, 3), np.uint8))
    def test_pause_moves_deadlines_instead_of_skipping_images(self, read, load):
        replay = CameraReplay(Path("."), "example")
        batches = []
        now = 0.

        def advance(seconds):
            nonlocal now
            if replay.paused.is_set():
                now += 3.
                replay.paused.clear()
            else:
                now += seconds
                if now < .03:
                    replay.paused.set()

        with patch("neuraldrive.stream.perf_counter", side_effect=lambda: now), \
                patch("neuraldrive.stream.sleep", side_effect=advance), \
                patch.object(replay.output, "publish", side_effect=batches.append):
            replay._produce()
        self.assertIsNone(replay.output.error)
        self.assertEqual([b.index for b in batches], [1, 2, 3])
        self.assertAlmostEqual(batches[-1].due-batches[0].due, 3.2)
        self.assertEqual(replay.skipped["late"], 0)

    @patch("neuraldrive.stream.load_camera_streams", side_effect=lambda *_: metadata())
    @patch("neuraldrive.stream.cv.imread", side_effect=lambda _: np.zeros((2, 4, 3), np.uint8))
    def test_late_producer_catches_up(self, read, load):
        # Simulate waking after both of the first two front deadlines.
        with patch("neuraldrive.stream.perf_counter", side_effect=[0.]+[.25]*100):
            with CameraReplay(Path("."), "late") as replay:
                batches = list(replay)
        self.assertEqual(replay.skipped["late"], 2)
        self.assertEqual([b.index for b in batches], [3])
        self.assertEqual(read.call_count, 6)

    @patch("neuraldrive.stream.load_camera_streams", side_effect=lambda *_: metadata())
    @patch("neuraldrive.stream.cv.imread", return_value=None)
    def test_decoder_error_reaches_consumer(self, read, load):
        with self.assertRaisesRegex(ValueError, "Invalid camera image"):
            with CameraReplay(Path("."), "broken") as replay:
                list(replay)
        self.assertFalse(replay.worker.is_alive())

    def test_invalid_age(self):
        for value in (-1, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "max_age_ms"):
                CameraReplay(Path("."), "unused", value)
