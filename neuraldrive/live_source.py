"""In-process DA3 input for the C++ viewer and callback DLL."""
import ctypes as ct
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import numpy as np
import torch

from neuraldrive.dataset import GRID
from neuraldrive.live_ground import MAX_HISTORY, RoadHistory
from neuraldrive.small import SmallDepth
from neuraldrive.stream import CameraReplay, DepthStream


class RoadFrame(ct.Structure):
    _fields_ = [("depth", ct.c_void_p), ("rgb", ct.c_void_p),
                ("cameras", (ct.c_float*10)*6)]


class Frame(ct.Structure):
    _fields_ = [("depth", ct.c_void_p), ("rgb", ct.c_void_p),
                ("cameras", (ct.c_float*17)*6), ("index", ct.c_uint32),
                ("history_count", ct.c_uint32), ("history", RoadFrame*MAX_HISTORY),
                ("previous_index", ct.c_uint32), ("to_previous", ct.c_float*12)]


def calibration(batch, intrinsics, origin):
    # Invert the rigid reference-ego -> capture-camera transforms exactly once.
    poses = np.stack([batch.cameras[name][0] for name in GRID])
    r = poses[:, :3, :3].transpose(0, 2, 1)
    data = np.empty((6, 17), np.float32)
    view = data[:, :12].reshape(6, 3, 4)
    view[:, :, :3] = r
    view[:, :, 3:] = -r @ poses[:, :3, 3:]
    data[:, 12:16] = intrinsics[:, [0, 1, 0, 1], [0, 1, 2, 2]]
    data[:, 16] = [(batch.frame[n]["timestamp"]-origin)*1.e-6 for n in GRID]
    if not np.isfinite(data).all() or np.any(data[:, 12:14] <= 0) or np.any(data[:, 16] < 0):
        raise ValueError("Invalid live camera calibration or timestamp")
    return data


def temporal_pose(frame, batch, previous):
    frame.previous_index = 0
    if previous is None or batch.scene != previous.scene or batch.index <= previous.index:
        return
    gap = batch.frame["CAM_FRONT"]["timestamp"] - previous.frame["CAM_FRONT"]["timestamp"]
    if not 0 < gap <= 300_000:
        return
    # Convert rear-axle poses to the midpoint used by the Gaussian buffers.
    transform = np.linalg.solve(previous.poses["CAM_FRONT"], batch.poses["CAM_FRONT"])
    transform[:3, 3] += 1.38*transform[:3, 0]
    transform[0, 3] -= 1.38
    if not np.isfinite(transform).all():
        raise ValueError("Invalid relative vehicle pose")
    np.ctypeslib.as_array(frame.to_previous)[:] = transform[:3].ravel()
    frame.previous_index = previous.index


def fill_frame(frame, result, origin, device, history=None, previous=None):
    depth, rgb = result.maps.depth, result.maps.rgb
    for tensor, shape, dtype in ((depth, (6, 196, 336), torch.float32),
                                 (rgb, (6, 196, 336, 3), torch.uint8)):
        if (not tensor.is_cuda or tensor.device.index != device or tensor.dtype != dtype
                or tensor.shape != shape or not tensor.is_contiguous()):
            raise ValueError("Unexpected DA3 CUDA tensor layout or device")
    frame.depth = depth.data_ptr()
    frame.rgb = rgb.data_ptr()
    frame.index = result.source.index
    temporal_pose(frame, result.source, previous)
    np.ctypeslib.as_array(frame.cameras)[:] = calibration(result.source, result.maps.intrinsics, origin)
    prior = history.update(result, origin) if history else []
    frame.history_count = len(prior)
    for slot, (view, data) in zip(frame.history, prior):
        slot.depth = view.depth.data_ptr()
        slot.rgb = view.rgb.data_ptr()
        np.ctypeslib.as_array(slot.cameras)[:] = data


class DepthSource:
    """Keep the model, but never a stream or tensor history, across recordings."""

    def __init__(self, catalog, ground_history, temporal, backend="pytorch", directory=""):
        if ct.sizeof(Frame) != 3560 or GRID[1] != "CAM_FRONT" or GRID[4] != "CAM_BACK":
            raise RuntimeError("Unexpected live frame layout or camera order")
        if backend not in ("pytorch", "torchscript"):
            raise ValueError("The Python replay supports pytorch or torchscript. Use the native demo for TensorRT.")
        os.environ.setdefault("DA3_LOG_LEVEL", "WARN")
        self.catalog = catalog
        self.ground_history = ground_history
        self.temporal = temporal
        self.pool = ThreadPoolExecutor(max_workers=len(GRID))
        if backend == "pytorch":
            self.model = SmallDepth(pool=self.pool)
        else:
            from neuraldrive.native_depth import TorchScriptDepth
            self.model = TorchScriptDepth(directory, self.pool)
        self.device = torch.cuda.current_device()
        self.stream = self.current = self.history = None
        self.session = ExitStack()
        self.warmed = False

    def start(self, scene):
        self.stop()
        replay = CameraReplay(self.catalog.root, scene, catalog=self.catalog)
        if not self.warmed:
            self.model.warmup(replay)
            self.warmed = True
        self.history = RoadHistory(self.ground_history)
        self.origin = replay.events[0][0]
        self.stream = self.session.enter_context(DepthStream(replay, self.model))

    def pause(self, paused):
        event = self.stream.replay.paused
        if paused:
            event.set()
        else:
            event.clear()

    def poll(self):
        try:
            result = self.stream.output.poll()
        except StopIteration:
            return None
        if result is None:
            return b""
        frame = Frame()
        previous = self.current.source if self.temporal and self.current is not None else None
        fill_frame(frame, result, self.origin, self.device, self.history, previous)
        # Only the descriptor crosses the bridge. Keep its CUDA buffers alive.
        self.current = result
        return bytes(frame)

    def stop(self):
        self.session.close()
        self.stream = self.current = self.history = None

    def close(self):
        self.stop()
        self.pool.shutdown()
        if hasattr(self.model, "close"):
            self.model.close()
