'Back-project saved camera depths into the LiDAR-time ego frame.'
from pathlib import Path
import argparse
import json
import numpy as np

from neuraldrive.geometry import Dataset, dense, export_cloud, save_ply


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("data/nuscenes"))
    ap.add_argument("--scene", default="scene-0061")
    ap.add_argument("--frame", type=int, default=20)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--ply", action="store_true", help="Save calibrated Large RGB points")
    ap.add_argument("--ply-only", action="store_true",
                    help="Export only the edge-filtered Large cloud for the Vulkan viewer")
    args = ap.parse_args()
    data = Dataset(args.root, args.scene)
    if args.stride < 1 or not 1 <= args.frame <= len(data.frames):
        ap.error("Invalid stride or frame")
    frame = data.frames[args.frame-1]
    prefix = f"{args.scene}-{args.frame:03d}"
    base = Path("outputs")
    out = base / "dense" / prefix
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads((base/"da3-metric-report.json").read_text())
    if prefix not in report["frames"]:
        ap.error("Missing metric calibration for " + prefix)
    scores = report["frames"][prefix]
    with np.load(base/f"{prefix}-metric.npz") as maps:
        if args.ply and not args.ply_only:
            path = out/"large.ply"
            points, colors = dense(data, frame, maps, scores, args.stride)
            save_ply(path, points, colors)
            count = len(points)
        else:
            path = out/"large-filtered.ply"
            count = export_cloud(path, data, frame, maps, scores, args.stride, reference="LIDAR_TOP")
    print(path, count, "points")


if __name__ == "__main__":
    main()
