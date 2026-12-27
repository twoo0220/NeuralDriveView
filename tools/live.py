"""Drive the Vulkan Orbit window from live CUDA depth, without scene files."""
import argparse
import ctypes as ct
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import torch

from neuraldrive.dataset import GRID, SCENE
from neuraldrive.live_ground import MAX_HISTORY, RoadHistory
from neuraldrive.live_source import Frame, fill_frame
from neuraldrive.small import MODEL, SmallDepth
from neuraldrive.stream import CameraReplay, DepthStream

DLL = Path("build/interop/Release/ndv_live.dll")


def report(name, seconds):
    p50, p95 = np.percentile(seconds, [50, 95])*1000
    print(f"{name:17} p50={p50:.2f} p95={p95:.2f} max={max(seconds)*1000:.2f} ms")


Poll = ct.CFUNCTYPE(ct.c_int, ct.POINTER(Frame))
Present = ct.CFUNCTYPE(ct.c_int, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_float)
Capture = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_uint32, ct.c_uint32, ct.c_int)


class Callbacks(ct.Structure):
    _fields_ = [("poll", Poll), ("present", Present), ("device", ct.c_int), ("rotate", ct.c_int),
                ("capture_index", ct.c_uint32), ("capture", Capture)]


def run(library, replay, model, rotate, snapshot=None, ground_history=MAX_HISTORY, temporal=True):
    if ct.sizeof(Frame) != 3560 or GRID[1] != "CAM_FRONT" or GRID[4] != "CAM_BACK":
        raise RuntimeError("Unexpected live frame layout or camera order")
    history = RoadHistory(ground_history)
    entry = library.ndv_live_run_v3
    entry.argtypes = [ct.POINTER(Callbacks), ct.c_char_p, ct.c_uint]
    entry.restype = ct.c_int
    device = torch.cuda.current_device()
    stream = DepthStream(replay, model)
    current = error = None
    eof = False
    frames, updates, fusion = [], [], []
    origin = replay.events[0][0]

    @Poll
    def poll(pointer):
        nonlocal current, error, eof
        try:
            if stream.worker.ident is None:
                stack.enter_context(stream)  # Start after swapchain and CUDA allocations.
            try:
                result = stream.output.poll()
            except StopIteration:
                eof = True
                return -1
            if result is None:
                return 0
            # Keep both tensor allocations alive until native CUDA work completes.
            previous = current.source if temporal and current is not None else None
            fill_frame(pointer.contents, result, origin, device, history, previous)
            current = result
            return 1
        except BaseException as exc:
            error = exc
            return -2

    @Present
    def present(index, visible, fused, adjusted, scale):
        nonlocal error
        try:
            now = perf_counter()
            batch = current.source
            if index != batch.index or (frames and index < frames[-1][1]):
                raise RuntimeError("Unexpected live camera index")
            if not frames or index != frames[-1][1]:
                fusion.append((fused, adjusted, scale))
                updates.append((now-batch.supplied, now-batch.due+max(batch.ages_ms.values())/1000,
                                now-current.ready, current.ready-current.started))
            frames.append((now, index, visible, now-batch.due, now-current.ready))
            return 0
        except BaseException as exc:
            error = exc
            return -1

    captured = None

    @Capture
    def capture(pointer, width, height, bgra):
        nonlocal captured, error
        try:
            rgba = np.frombuffer(ct.string_at(pointer, width*height*4), np.uint8).reshape(height, width, 4)
            captured = cv.cvtColor(rgba, cv.COLOR_BGRA2BGR if bgra else cv.COLOR_RGBA2BGR)
            return 0
        except BaseException as exc:
            error = exc
            return -1

    midpoint = len(replay.streams["CAM_FRONT"])//2
    callbacks = Callbacks(poll, present, device, rotate, midpoint, capture if snapshot else Capture())
    message = ct.create_string_buffer(1024)
    with ExitStack() as stack:
        status = entry(ct.byref(callbacks), message, len(message))
    if error is not None:
        raise error
    if status:
        raise RuntimeError(message.value.decode(errors="replace"))
    if captured is not None:
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        if not cv.imwrite(str(snapshot), captured):
            raise OSError(f"Could not save {snapshot}")
        print(f"Saved {snapshot} (one GPU readback during measurement)")
    elif snapshot:
        print("Snapshot unavailable before the midpoint")
    if not frames:
        if eof:
            raise ValueError("No depth updates. Check --scene and --max-age-ms.")
        return

    times, indices, counts, age, depth_age = np.asarray(frames).T
    elapsed = times[-1]-replay.started
    if eof and (stream.completed+replay.output.replaced != replay.published
                or not updates or max(counts) == 0):
        raise RuntimeError("Incomplete live playback or empty scene")
    print(f"{replay.scene} ground_history={ground_history} complete={eof} elapsed={elapsed:.3f}s "
          f"input={replay.published} depth={stream.completed} scenes={len(updates)} "
          f"updates={len(updates)/elapsed:.2f} Hz last_ref={int(indices[-1])}")
    print(f"skipped={replay.skipped} input_replaced={replay.output.replaced} "
          f"depth_replaced={stream.output.replaced} visible={int(min(counts))}..{int(max(counts))}")
    if temporal:
        fused, adjusted, scale = np.asarray(fusion).T
        print(f"temporal per update (median) colour={np.median(fused):.0f} "
              f"position={np.median(adjusted):.0f} absolute_scale_change={np.median(abs(scale-1)):.1%}")
    if len(times)>1:
        gaps = np.diff(times)
        print(f"presents={len(times)} fps={1/gaps.mean():.2f} over_33ms={sum(gaps>1/30)}")
        report("present_interval", gaps)
    for key, values in zip(("supply_to_present", "oldest_to_present", "ready_to_present", "predict"),
                           np.asarray(updates).T):
        report(key, values)
    report("front_age", age)
    report("depth_age", depth_age)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/nuscenes"))
    parser.add_argument("--scene", default=SCENE)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--dll", type=Path, default=DLL)
    parser.add_argument("--max-age-ms", type=float, default=150.)
    parser.add_argument("--ground-history", type=int, default=MAX_HISTORY, choices=[0, *range(2, MAX_HISTORY+1)],
                        help="Number of previous positions for road recovery, 0 disables it")
    parser.add_argument("--rotate", action="store_true", help="Automatically orbit at 20 degrees/s")
    parser.add_argument("--no-temporal", action="store_true", help="Disable static surface fusion")
    parser.add_argument("--snapshot", type=Path, help="Save one mid-scene Vulkan image as PNG")
    args = parser.parse_args()
    if not args.dll.is_file():
        parser.error(f"Missing {args.dll}. Build ndv_live with NDV_CUDA_INTEROP=ON.")
    if args.snapshot and args.snapshot.suffix.lower() != ".png":
        parser.error("--snapshot needs a .png path")
    os.environ.setdefault("DA3_LOG_LEVEL", "WARN")
    library = ct.CDLL(str(args.dll.resolve()))
    replay = CameraReplay(args.root, args.scene, args.max_age_ms)
    with ThreadPoolExecutor(max_workers=len(GRID)) as pool:
        model = SmallDepth(args.model, pool=pool)
        model.warmup(replay)
        run(library, replay, model, args.rotate, args.snapshot, args.ground_history, not args.no_temporal)


if __name__ == "__main__":
    main()
