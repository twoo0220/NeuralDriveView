"""Causal replay of a single nuScenes camera scene at its recorded cadence."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Condition, Event, Thread
from time import perf_counter, sleep
from typing import TYPE_CHECKING

import cv2 as cv
import numpy as np

from neuraldrive.dataset import CHANNELS, load_camera_streams
from neuraldrive.depth_input import REFERENCE
from neuraldrive.geometry import camera_matrices, transform

if TYPE_CHECKING:
    from neuraldrive.small import DepthMaps


@dataclass(frozen=True)
class CameraBatch:
    scene: str
    index: int                    # one-based CAM_FRONT sample, including sweeps
    frame: dict                   # raw sample_data by channel
    images: dict                  # read-only, native-resolution uint8 BGR
    poses: dict                   # ego -> global at each sensor timestamp
    cameras: dict                 # (reference ego -> camera, intrinsics)
    due: float                    # scheduled CAM_FRONT arrival, perf_counter seconds
    supplied: float               # actual CAM_FRONT input before decode
    ready: float                  # all six images and transforms available

    @property
    def ages_ms(self):
        ref = self.frame[REFERENCE]["timestamp"]
        return {n: (ref-row["timestamp"])/1000 for n, row in self.frame.items()}


class Latest:
    """Single pending item. The producer never waits for the consumer."""

    def __init__(self):
        self.condition = Condition()
        self.pending = None
        self.closed = False
        self.error = None
        self.replaced = 0

    def publish(self, item):
        with self.condition:
            if self.closed:
                return
            if self.pending is not None:
                self.replaced += 1
            self.pending = item
            self.condition.notify()

    def close(self, error=None):
        with self.condition:
            self.closed = True
            self.error = error
            self.condition.notify_all()

    def __iter__(self):
        return self

    def __next__(self):
        with self.condition:
            self.condition.wait_for(lambda: self.pending is not None or self.closed)
            return self._take()

    def poll(self):
        """Take without waiting. Return None while idle, raise StopIteration at EOF."""
        with self.condition:
            return self._take()

    def _take(self):
        if self.error is not None:
            raise self.error
        if self.pending is None and self.closed:
            raise StopIteration
        item, self.pending = self.pending, None
        return item


def arrivals(streams):
    """Order equal timestamps before the reference so ties are eligible."""
    events = [(row["timestamp"], n, i) for n in CHANNELS for i, row in enumerate(streams[n])]
    return sorted(events, key=lambda e: (e[0], e[1] == REFERENCE))


def select_frame(latest, max_age_ms):
    """Return a snapshot containing only previously received camera rows."""
    if any(n not in latest for n in CHANNELS):
        return None, "incomplete"
    ref = latest[REFERENCE]["timestamp"]
    times = [latest[n]["timestamp"] for n in CHANNELS]
    if max(times) > ref:
        raise ValueError("Future camera sample in a causal batch")
    if ref-min(times) > max_age_ms*1000:
        return None, "stale"
    return {n: latest[n] for n in CHANNELS}, None


def _decode(root, row):
    image = cv.imread(str(root/row["filename"]))
    if image is None or image.shape != (row["height"], row["width"], 3):
        raise ValueError(f"Invalid camera image: {row['filename']}")
    # A slow consumer and the next bundle can reference the same image.
    image.setflags(write=False)
    return image


class CameraReplay:
    """Use as a context manager. Each instance owns exactly one scene and clock."""

    def __init__(self, root, scene, max_age_ms=150., *, catalog=None):
        if not np.isfinite(max_age_ms) or max_age_ms < 0:
            raise ValueError("max_age_ms must be finite and nonnegative")
        self.root, self.scene, self.max_age_ms = root, scene, max_age_ms
        self.streams, self.cal, self.poses = (load_camera_streams(root, scene) if catalog is None
                                             else catalog.load(scene))
        self.events = arrivals(self.streams)
        self.output = Latest()
        self.stop = Event()
        self.paused = Event()
        self.worker = Thread(target=self._produce, name="camera-replay")
        self.skipped = dict(incomplete=0, stale=0, late=0)
        self.published = 0
        self.decoded = 0
        self.started = self.finished = None

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.worker.join()

    def __iter__(self):
        if self.worker.ident is None:
            raise RuntimeError("Enter CameraReplay with a with statement before iterating")
        return iter(self.output)

    def _produce(self):
        try:
            with ThreadPoolExecutor(max_workers=len(CHANNELS)) as pool:
                self._play(pool)
        except BaseException as exc:
            self.output.close(exc)
        else:
            self.finished = perf_counter()
            self.output.close()

    def _play(self, pool):
        latest, jobs = {}, {}
        first = self.events[0][0]
        start = self.started = perf_counter()
        for timestamp, name, i in self.events:
            due = start + (timestamp-first)*1e-6
            # Short sleeps keep cancellation responsive and avoid rounding
            # sub-frame waits to the Windows event timer tick.
            while not self.stop.is_set():
                if self.paused.is_set():
                    begin = perf_counter()
                    while self.paused.is_set() and not self.stop.is_set():
                        sleep(.01)
                    start += perf_counter() - begin
                    due = start + (timestamp-first)*1e-6
                    continue
                remaining = due-perf_counter()
                if remaining <= 0:
                    break
                sleep(min(remaining, .02))
            if self.stop.is_set():
                return
            rows = self.streams[name]
            # The next timestamp is used only to expire late input. Never
            # open an image before its capture time on the replay clock.
            expires = (start + (rows[i+1]["timestamp"]-first)*1e-6
                       if i+1 < len(rows) else float("inf"))
            if name in jobs:
                jobs[name].result()  # at most one decode job per camera
            supplied = perf_counter()
            if supplied >= expires:
                if name == REFERENCE:
                    self.skipped["late"] += 1
                latest.pop(name, None)
                continue
            latest[name] = rows[i]
            jobs[name] = pool.submit(_decode, self.root, rows[i])
            self.decoded += 1
            if name != REFERENCE:
                continue
            frame, reason = select_frame(latest, self.max_age_ms)
            if reason:
                self.skipped[reason] += 1
                continue
            images = {n: jobs[n].result() for n in CHANNELS}
            poses = {n: transform(self.poses[row["ego_pose_token"]]) for n, row in frame.items()}
            cameras = {n: camera_matrices(poses[REFERENCE], poses[n], self.cal[row["calibrated_sensor_token"]])
                       for n, row in frame.items()}
            ready = perf_counter()
            if ready >= expires:
                self.skipped["late"] += 1
                continue
            self.output.publish(CameraBatch(self.scene, i+1, frame, images, poses, cameras,
                                            due, supplied, ready))
            self.published += 1
        for job in jobs.values():
            job.result()


@dataclass(frozen=True)
class DepthBatch:
    source: CameraBatch
    maps: "DepthMaps"
    started: float
    ready: float


class DepthStream:
    """Own a replay and run one prediction at a time, independent of display."""

    def __init__(self, replay, predict, *, on_ready=None):
        self.replay, self.predict = replay, predict
        self.on_ready = on_ready
        self.output = Latest()
        self.worker = Thread(target=self._produce, name="depth-stream")
        self.completed = 0

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.replay.stop.set()
        self.worker.join()

    def __iter__(self):
        if self.worker.ident is None:
            raise RuntimeError("Enter DepthStream with a with statement before iterating")
        return iter(self.output)

    def _produce(self):
        try:
            with self.replay as batches:
                for batch in batches:
                    if batches.stop.is_set():
                        break
                    started = perf_counter()
                    maps = self.predict(batch.images, batch.cameras)
                    result = DepthBatch(batch, maps, started, perf_counter())
                    if self.on_ready is not None:
                        self.on_ready(result)
                    self.output.publish(result)
                    self.completed += 1
        except BaseException as exc:
            self.output.close(exc)
        else:
            self.output.close()
