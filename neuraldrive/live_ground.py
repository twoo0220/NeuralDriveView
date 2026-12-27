"""Bounded, causal source views for the CUDA road backdrop."""
from collections import deque
from dataclasses import dataclass

import numpy as np

from neuraldrive.dataset import GRID
from neuraldrive.depth_input import REFERENCE

MAX_HISTORY = 12
MIN_DISTANCE = .7
MAX_AGE_US = 5_000_000


@dataclass(frozen=True)
class RoadObservation:
    # Retain only the two small CUDA tensors, never the full CameraBatch.
    depth: object
    rgb: object
    position: np.ndarray
    timestamps: np.ndarray
    world_to_pixel: np.ndarray


class RoadHistory:
    """Select distinct past poses. Hold borrowed GPU inputs until the next poll."""

    def __init__(self, limit=MAX_HISTORY):
        if limit != 0 and not 2 <= limit <= MAX_HISTORY:
            raise ValueError("Road history needs zero or 2 to 12 positions")
        self.views = deque(maxlen=limit)
        self.previous = None
        self._borrowed = []

    def update(self, result, origin):
        if not self.views.maxlen:
            return []
        batch = result.source
        pose = batch.poses[REFERENCE]
        times = np.array([batch.frame[n]["timestamp"] for n in GRID], np.int64)
        now = batch.frame[REFERENCE]["timestamp"]
        if times.max() != now or times.min() < origin:
            raise ValueError("Invalid road observation timestamps")
        if self.previous is not None:
            scene, index, stamp = self.previous
            if (scene != batch.scene or batch.index <= index or not 0 < now-stamp <= 800_000):
                self.views.clear()
        self.previous = batch.scene, batch.index, now
        while self.views and now-self.views[-1].timestamps.min() > MAX_AGE_US:
            self.views.pop()

        # z=0 in the current rear-axle frame. Translation and composition
        # stay in float64 until the global offsets have cancelled.
        plane = pose[:, [0, 1, 3]]
        prior = []
        for view in self.views:
            if view.timestamps.max() >= times.min():
                continue
            h = view.world_to_pixel @ plane
            data = np.empty((6, 10), np.float32)
            data[:, :9] = h.reshape(6, 9)
            data[:, 9] = (view.timestamps-origin)*1.e-6
            prior.append((view, data))

        # Extend the lifetime of exported tensors beyond possible deque eviction.
        self._borrowed = prior
        position = pose[:2, 3]
        if (not self.views or
                (self.views[0].timestamps.max() < times.min() and
                 all(np.linalg.norm(view.position-position) >= MIN_DISTANCE for view in self.views))):
            cameras = np.stack([batch.cameras[name][0][:3] for name in GRID])
            world_to_pixel = result.maps.intrinsics @ cameras @ np.linalg.inv(pose)
            self.views.appendleft(RoadObservation(result.maps.depth, result.maps.rgb,
                                                  position.copy(), times, world_to_pixel))
        return prior
