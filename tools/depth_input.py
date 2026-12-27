"""Inspect six DA3 metric maps and export a Vulkan point cloud or Gaussian scene."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from neuraldrive.dataset import GRID, SCENE
from neuraldrive.depth_input import MODES, REFERENCE, LidarUnavailable
from neuraldrive.geometry import Dataset, export_cloud
from neuraldrive.multiview import prepare_views


def confidence_preview(results):
    """Use a fixed 0..1 scale across cameras, frames and sensor modes."""
    tiles = []
    for name in GRID:
        result = results[name]
        weight = cv.resize(result.confidence, (400, 225), interpolation=cv.INTER_AREA)
        tile = cv.applyColorMap(np.rint(weight*255).astype(np.uint8), cv.COLORMAP_INFERNO)
        tile = cv.copyMakeBorder(tile, 32, 0, 0, 0, cv.BORDER_CONSTANT, value=(29, 22, 18))
        source = "DA3 + LiDAR" if result.lidar_corrected else "DA3"
        cv.putText(tile, f"{name}   /   {source}", (12, 22),
                   cv.FONT_HERSHEY_SIMPLEX, .51, (240, 240, 240), 1, cv.LINE_AA)
        tiles.append(tile)
    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    footer = np.full((44, grid.shape[1], 3), (29, 22, 18), np.uint8)
    ramp = np.tile(np.linspace(0, 255, 850, dtype=np.uint8), (12, 1))
    footer[16:28, 174:1024] = cv.applyColorMap(ramp, cv.COLORMAP_INFERNO)
    for label, x in [("Low weight   0", 22), ("1   High weight", 1040)]:
        cv.putText(footer, label, (x, 28), cv.FONT_HERSHEY_SIMPLEX, .55,
                   (240, 240, 240), 1, cv.LINE_AA)
    return np.vstack([grid, footer])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/nuscenes"))
    parser.add_argument("--scene", default=SCENE)
    parser.add_argument("--frame", type=int, default=20)
    parser.add_argument("--depth-mode", choices=MODES, default="auto")
    parser.add_argument("--max-skew-ms", type=float, default=100.)
    parser.add_argument("--infer", action="store_true", help="Run local DA3Metric-Large instead of reading NPZ")
    parser.add_argument("--ply", action="store_true", help="Write a mode-specific Vulkan point cloud")
    parser.add_argument("--gaussian", action="store_true", help="Write a Vulkan Gaussian scene (.ndvg)")
    parser.add_argument("--refine", action="store_true", help="Refine depth and adapt Gaussian sampling")
    parser.add_argument("--align", action="store_true", help="Align neighbouring depths and colours (includes --refine)")
    parser.add_argument("--ground-history", type=int, choices=range(2, 11), default=0,
                        help="Recover a ground backdrop from 2 to 10 previous keyframes")
    parser.add_argument("--stride", type=int, choices=range(3, 17), default=6,
                        help="Gaussian sampling interval in pixels (default 6)")
    parser.add_argument("--preview", action="store_true", help="Write a six-camera confidence PNG")
    parser.add_argument("--save-confidence", action="store_true", help="Write full-resolution float32 NPZ maps")
    args = parser.parse_args()
    args.refine |= args.align
    if args.ground_history and not args.gaussian:
        parser.error("--ground-history requires --gaussian")
    data = Dataset(args.root, args.scene, require_lidar=False)
    if not 1 <= args.frame <= len(data.frames):
        parser.error("Invalid frame index")
    frame = data.frames[args.frame-1]
    prefix = f"{args.scene}-{args.frame:03d}"
    base = Path("outputs")
    sky = {} if args.refine else None
    try:
        if args.infer:
            from depth_anything_3.api import DepthAnything3
            from neuraldrive.depth import MODEL, infer_metric_maps
            if not (MODEL/"model.safetensors").is_file():
                parser.error(f"Missing local weights in {MODEL}")
            model = DepthAnything3.from_pretrained(str(MODEL.resolve())).to("cuda").eval()
            maps = infer_metric_maps(data, model, args.frame, sky_masks=sky)
        else:
            path = base/f"{prefix}-metric.npz"
            if not path.is_file():
                parser.error(f"Missing {path}. Run with --infer in the DA3 environment.")
            with np.load(path) as cached:
                maps = dict(cached)
        results, images = prepare_views(data, frame, maps, args.depth_mode, max_skew_ms=args.max_skew_ms,
                                        refine=args.refine, align=args.align, sky_masks=sky)
    except LidarUnavailable as exc:
        parser.error(f"LiDAR required: {exc}")
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))

    print(f"{prefix} mode={args.depth_mode} reference={REFERENCE}")
    tag = args.depth_mode + ("-aligned" if args.align else "-refined" if args.refine else "")
    if args.refine:
        print(f"Refined depth, sky masks={len(sky)}/{len(results)}")
    for name, result in results.items():
        source = "lidar" if result.lidar_corrected else "camera"
        print(f"{name:16} {source:6} scale={result.scale:.6f}  "
              f"mean_weight={result.confidence.mean():.3f}  {result.reason}")
    folder = base/"dense"/prefix
    if args.preview or args.save_confidence or args.ply or args.gaussian:
        folder.mkdir(exist_ok=True, parents=True)
    if args.preview:
        preview = folder/f"confidence-{tag}.png"
        if not cv.imwrite(str(preview), confidence_preview(results)):
            raise OSError(preview)
        print(preview)
    if args.save_confidence:
        archive = folder/f"confidence-{tag}.npz"
        np.savez_compressed(archive, **{n: r.confidence for n, r in results.items()})
        print(archive)
    if args.ply:
        output = folder/f"depth-{tag}.ply"
        corrected = {name: result.meters for name, result in results.items()}
        count = export_cloud(output, data, frame, corrected, None, 3, reference=REFERENCE, images=images)
        print(output, count, "points")
    if args.gaussian:
        from neuraldrive.gaussian import export_gaussians
        suffix = "-ground" if args.ground_history else ""
        output = folder/f"depth-{tag}{suffix}.ndvg"
        count = export_gaussians(output, data, frame, results, args.stride,
                                 ground_history=args.ground_history, images=images)
        print(output, count, "Gaussians, stride", args.stride)


if __name__ == "__main__":
    main()
