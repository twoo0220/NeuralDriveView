'Play constant-rate videos or timestamped nuScenes mini camera images.'
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import cv2
import numpy as np
import time

from neuraldrive.dataset import GRID, align, load_scene


def tile_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    if image is None:
        raise SystemExit(f"Decode failed: {path}")
    return cv2.resize(image, (400, 225))


def mosaic(root, streams, matches, index, pool, cache):
    canvas = np.full((580, 1200, 3), (28, 22, 18), np.uint8)
    pending = {}
    for channel in GRID:
        pos = matches[channel][0][index]
        if channel not in cache or cache[channel][0] != pos:
            path = root / streams[channel][pos]["filename"]
            pending[channel] = pool.submit(tile_image, path)
    for slot, channel in enumerate(GRID):
        ids, offsets = matches[channel]
        pos = ids[index]
        reused = channel not in pending
        if not reused:
            cache[channel] = pos, pending[channel].result()
        x, y = (slot % 3) * 400, (slot // 3) * 255
        canvas[y+30:y+255, x:x+400] = cache[channel][1]
        label = channel[4:].replace("_", " ")
        state = "REF" if channel == "CAM_FRONT" else ("REUSE" if reused else "NEW")
        color = (65, 188, 255) if reused else (203, 231, 232)
        for dx, text in [(9, label), (143, f"#{pos+1}"), (211, f"{offsets[index]:+.2f} ms"), (332, state)]:
            cv2.putText(canvas, text, (x+dx, y+20), cv2.FONT_HERSHEY_SIMPLEX,
                        .48, color, 1, cv2.LINE_AA)
    return canvas


def front_frames(root, scene):
    streams, _ = load_scene(root, scene, ("CAM_FRONT",))
    rows = streams["CAM_FRONT"]
    start = rows[0]["timestamp"]
    return [((r["timestamp"] - start) / 1_000_000, root / r["filename"]) for r in rows]


def play(path, headless=False, scene=None, grid=False):
    if grid:
        streams, _ = load_scene(path, scene)
        matches = align(streams)
        rows = streams["CAM_FRONT"]
        frames = [((r["timestamp"] - rows[0]["timestamp"]) / 1e6, path / r["filename"]) for r in rows]
        pool = ThreadPoolExecutor(max_workers=6)
        cache = {}
    else:
        frames = front_frames(path, scene) if scene else None
    cap = None if frames else cv2.VideoCapture(str(path))
    title = f"NeuralDriveView | {scene or path.name} | Q / Esc to exit"
    try:
        if frames:
            total = len(frames)
            fps = (total - 1) / frames[-1][0]
            print(f"{scene} CAM_FRONT frames={total} span={frames[-1][0]:.3f}s avg_fps={fps:.2f}")
        else:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
                raise SystemExit(f"Cannot open video or read FPS: {path}")
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stamps = deque(maxlen=max(2, round(fps) + 1))
        delays = []
        index = dropped = 0
        previous = "Previous frame: --"
        clock = time.perf_counter
        start = clock()
        while True:
            if frames and index == total:
                # Hold the last image for one mean frame interval.
                time.sleep(max(0, start + frames[-1][0] + 1 / fps - clock()))
                break
            timestamp = frames[index][0] if frames else index / fps
            deadline = start + timestamp
            remaining = deadline - clock()
            if remaining > 0:
                time.sleep(remaining)
            supplied = clock()
            if cap is not None and not cap.grab():
                if total > index:
                    print(f"Early EOF: read {index} of {total} reported frames")
                break
            index += 1
            next_time = frames[index][0] if frames and index < total else index / fps
            if index != total and supplied >= start + next_time:
                dropped += 1
                continue
            if grid:
                canvas = mosaic(path, streams, matches, index - 1, pool, cache)
            elif frames:
                frame = cv2.imread(str(frames[index - 1][1]))
            else:
                _, frame = cap.retrieve()
            if not grid:
                if frame is None:
                    raise SystemExit(f"Decode failed at frame {index}")
                h, w = frame.shape[:2]
                scale = min(640 / w, 360 / h)
                w, h = max(1, round(w * scale)), max(1, round(h * scale))
                x, y = (640 - w) // 2, (360 - h) // 2
                canvas = np.zeros((430, 640, 3), np.uint8)
                canvas[y:y+h, x:x+w] = cv2.resize(frame, (w, h))
            rate = (len(stamps)-1)/(stamps[-1]-stamps[0]) if len(stamps)>1 else 0
            lines = [
                f"Frame {index}   Source {timestamp:.3f}s   Input {supplied-start:.3f}s   Dropped {dropped}",
                previous,
                f"FPS {rate:.2f} / {fps:.2f}    Q / Esc to exit",
            ]
            for row, line in enumerate(lines):
                cv2.putText(canvas, line, (10, canvas.shape[0] - 51 + 22*row),
                            cv2.FONT_HERSHEY_SIMPLEX, .52, (180, 235, 235), 1, cv2.LINE_AA)
            key = -1
            if not headless:
                cv2.imshow(title, canvas)
                key = cv2.waitKey(1) & 255
            out = clock()
            stamps.append(out)
            delays.append((out - supplied)*1000)
            previous = f"#{index}   In {supplied-start:.3f}s   Out {out-start:.3f}s   Delay {delays[-1]:.2f}ms"
            if not headless and (key in (27, ord('q')) or
                                 cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1):
                break
        if not delays:
            raise SystemExit("No frames rendered")
        elapsed = clock() - start
        median, p95 = np.percentile(delays, [50, 95])
        mode = "headless" if headless else "GUI"
        print(f"{mode} frames={len(delays)} dropped={dropped} elapsed={elapsed:.3f}s "
              f"fps={len(delays)/elapsed:.2f} median={median:.2f}ms p95={p95:.2f}ms")
    finally:
        if grid:
            pool.shutdown()
        if cap is not None:
            cap.release()
        if not headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Video file or nuScenes dataset root")
    parser.add_argument("--scene", help="nuScenes mini scene name, e.g. scene-0061")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--grid", action="store_true", help="Show all six nuScenes cameras")
    args = parser.parse_args()
    if args.grid and not args.scene:
        parser.error("--grid requires --scene")
    play(args.source, args.headless, args.scene, args.grid)
