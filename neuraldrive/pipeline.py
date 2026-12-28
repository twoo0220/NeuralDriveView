"""Build the fixed-view background and depth cache in capture order."""
import argparse
import json
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter as clock

import cv2 as cv
import numpy as np

from neuraldrive.dataset import CHANNELS, SCENE, annotations, output_root
from neuraldrive.geometry import Dataset, camera_points, virtual
from neuraldrive.renderer import (
    EYE, TARGET, history_layers, merge_history, merge_layers, write_history,
)


def _cpu_layers(pool, data, frame, maps, images, path):
    def build(name):
        return camera_points(data, frame, name, images[name], maps[name], 1., 3, 1.25)

    parts = list(pool.map(build, CHANNELS))
    points, colors, keep = [np.concatenate(items) for items in zip(*parts)]
    del parts
    full = pool.submit(virtual, points, colors, EYE, TARGET, return_depth=True)
    filtered, rgb = points[keep], colors[keep]
    strict = pool.submit(virtual, filtered, rgb, EYE, TARGET, return_depth=True)
    if path is not None:
        write_history(frame, filtered, rgb, path)
    staged = clock()
    return (*full.result(), len(points), *strict.result(), len(filtered)), staged, None


def _cuda_layers(pool, data, frame, maps, images, path):
    from neuraldrive.cuda import cloud, raster

    points, colors, keep = cloud(data, frame, maps, images)
    saved = None
    if path is not None:
        saved = pool.submit(write_history, frame, points[keep].cpu().numpy(),
                            colors[keep].cpu().numpy(), path)
    full, strict = raster(points, colors, EYE, TARGET, keep)
    staged = clock()
    return (*full, len(points), *strict, int(keep.sum())), staged, saved


def render_frame(data, boxes, model, i, *, cuda=False, maps=None,
                 history_path=None, history_dir=None, batch=6):
    """Render one 1-based keyframe. Supplied metric maps bypass inference."""
    import torch
    from neuraldrive.depth import calibrate, infer_maps, inputs, predict

    frame = data.frames[i-1]

    def decode(name):
        path = data.root / frame[name]["filename"]
        image = cv.imread(str(path))
        if image is None:
            raise ValueError(path)
        return image

    def past():
        return list(history_layers(data, boxes, i, EYE, TARGET, history_dir))

    layers = _cuda_layers if cuda else _cpu_layers
    start = clock()
    context = torch.inference_mode() if cuda else nullcontext()
    with context, ThreadPoolExecutor(max_workers=5) as pool:
        history = pool.submit(past)
        images = dict(zip(CHANNELS, pool.map(decode, CHANNELS)))
        if maps is None:
            if cuda:
                x = inputs(model, images).cuda()
                raw = predict(model, x, batch, torch.bfloat16).cpu().numpy()
                maps = calibrate(data, frame, images, raw)[0]
            else:
                maps = infer_maps(data, model, i, images)
        inferred = clock()
        values, staged, saved = layers(pool, data, frame, maps, images, history_path)
        image, depth, mask, *_ = merge_layers(*values)
        image, depth = merge_history(image, depth, mask, history.result())
        if saved is not None:
            saved.result()
    return image, depth, [inferred-start, staged-inferred, clock()-staged]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="Use independent CUDA cache and batch inference")
    args = parser.parse_args()
    data = Dataset(Path("data/nuscenes"), SCENE)
    root = output_root(args.cuda)
    folder = root / "sequence" / SCENE
    history = root / "history" / SCENE
    for path in (folder, history):
        path.mkdir(exist_ok=True, parents=True)
    pending = [i for i in range(1, len(data.frames)+1)
               if not all((p/f"{i:03d}.npz").is_file() for p in (folder, history))]
    if not pending:
        print("All frames cached")
        return
    boxes = annotations(data.root)
    model = None
    report = json.loads(Path("outputs/da3-metric-report.json").read_text())["frames"]
    for i in pending:
        frame = data.frames[i-1]
        prefix = f"{SCENE}-{i:03d}"
        dest = folder / f"{i:03d}.npz"
        cache = history / dest.name
        maps = None
        if prefix in report:
            with np.load(Path("outputs")/f"{prefix}-metric.npz") as old:
                maps = {k: old[k]*report[prefix][k]["metric_calibrated"]["scale"] for k in old.files}
        elif model is None:
            from depth_anything_3.api import DepthAnything3
            from neuraldrive.depth import MODEL
            model = DepthAnything3.from_pretrained(str(MODEL.resolve())).to("cuda").eval()
        image, depth, _ = render_frame(data, boxes, model, i, cuda=args.cuda, maps=maps,
                                       history_dir=history, history_path=None if cache.exists() else cache)
        partial = dest.with_suffix(".partial.npz")
        np.savez(partial, image=image, depth=depth.astype(np.float32),
                 timestamp=frame["LIDAR_TOP"]["timestamp"], pose=data.ego(frame["LIDAR_TOP"]))
        partial.replace(dest)
        print("Cached", i, "of", len(data.frames), flush=True)


if __name__ == "__main__":
    main()
