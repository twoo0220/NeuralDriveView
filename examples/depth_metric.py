"""Build the metric depth and calibration cache for offline point clouds and video."""
from pathlib import Path
import argparse
import json
import numpy as np

from neuraldrive.dataset import SCENE
from neuraldrive.depth import FRAMES, MODEL, infer_metric_maps, score
from neuraldrive.geometry import Dataset


def cache(model, out):
    data = Dataset(Path("data/nuscenes"), SCENE)
    out.mkdir(parents=True, exist_ok=True)
    frames = {}
    for index in FRAMES:
        frame = data.frames[index-1]
        prefix = f"{SCENE}-{index:03d}"
        maps = infer_metric_maps(data, model, index)
        frames[prefix] = {name: score(data, frame, name, depth) for name, depth in maps.items()}
        path = out/f"{prefix}-metric.npz"
        np.savez_compressed(path, **maps)
        print(path, flush=True)
    (out/"da3-metric-report.json").write_text(json.dumps({"frames": frames}, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--download", action="store_true", help="Fetch the official 1.34 GB checkpoint")
    args = ap.parse_args()
    from depth_anything_3.api import DepthAnything3
    if args.download:
        from huggingface_hub import snapshot_download
        snapshot_download("depth-anything/DA3METRIC-LARGE",local_dir=str(MODEL),
                          allow_patterns=["config.json","model.safetensors"])
    if not (MODEL/"model.safetensors").is_file():
        ap.error("Missing weights. Run with --download.")
    model = DepthAnything3.from_pretrained(str(MODEL.resolve())).to("cuda").eval()
    cache(model, Path("outputs"))


if __name__ == "__main__":
    main()
