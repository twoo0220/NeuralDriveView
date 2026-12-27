"""Prepare a short nuScenes drive for the Vulkan viewer or encode its rendered frames."""
import argparse
from pathlib import Path
import struct
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from neuraldrive.dataset import SCENE
from neuraldrive.depth_input import MODES, REFERENCE
from neuraldrive.gaussian import HALF_WHEELBASE, export_gaussians
from neuraldrive.geometry import Dataset
from neuraldrive.multiview import prepare_views
from neuraldrive.temporal import TemporalFusion


def trajectory(data, first, last):
    """Horizontal poses of the axle midpoint relative to the first keyframe."""
    if not 1 <= first < last <= len(data.frames) or last-first >= 24:
        raise ValueError("Select 2 to 24 consecutive keyframes in one scene")
    rows = [frame[REFERENCE] for frame in data.frames[first-1:last]]
    times = np.array([row["timestamp"] for row in rows], np.int64)
    if np.any(np.diff(times) <= 0):
        raise ValueError("Non-increasing CAM_FRONT timestamps")
    poses = np.stack([data.ego(row) for row in rows])
    centers = poses[:, :2, 3] + HALF_WHEELBASE*poses[:, :2, 0]
    yaw = np.unwrap(np.arctan2(poses[:, 1, 0], poses[:, 0, 0]))
    c, s = np.cos(yaw[0]), np.sin(yaw[0])
    xy = (centers-centers[0]) @ np.array([[c, -s], [s, c]])
    return np.column_stack(((times-times[0])*1e-6, xy, yaw-yaw[0]))


def stabilize(args, source, folder):
    """Reuse the aligned scene without another depth inference pass."""
    manifest = source/"drive.txt"
    if not manifest.is_file():
        raise ValueError(f"Missing {manifest}. Prepare this range with --align first.")
    data = Dataset(args.root, args.scene, require_lidar=False)
    poses = trajectory(data, args.first, args.last)
    with manifest.open(encoding="ascii") as f:
        if (f.readline().split() != ["NDVDRIVE", "1", str(args.first), str(len(poses))]
                or not np.allclose(np.loadtxt(f), poses, atol=1e-8, rtol=0)):
            raise ValueError("Aligned drive does not match the selected scene and poses")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/"drive.txt"
    target.unlink(missing_ok=True)
    smooth = folder/"smooth.txt"
    if args.dynamic:
        smooth.unlink(missing_ok=True)
    fusion = TemporalFusion(data, dynamic=args.dynamic)
    for i in range(args.first, args.last+1):
        path = source/f"{i}.ndvg"
        with path.open("rb") as f:
            header = f.read(20)
            magic, version, stride, count, ground = struct.unpack("<4sIIII", header)
            if ((magic, version, stride) != (b"NDVG", 2, 64) or not ground < count <= 2**21
                    or path.stat().st_size != 20+64*count):
                raise ValueError(f"Invalid aligned scene {path}")
            records = np.fromfile(f, "<f4").reshape(count, 16)
        start = perf_counter()
        matched = fusion.update(i-1, records[ground:])
        ms = (perf_counter()-start)*1000
        with (folder/path.name).open("wb") as f:
            f.write(header)
            records.tofile(f)
        if args.dynamic:
            # Ground is a separate static prefix, not part of this mask.
            np.packbits(fusion.moving, bitorder="little").tofile(folder/f"{i}.motion")
        motion = f" motion_candidates={fusion.moving.sum()}" if args.dynamic else ""
        print(f"frame={i} fused={matched}/{count-ground}{motion} fusion_ms={ms:.1f}", flush=True)
    target.write_bytes(manifest.read_bytes())
    print(target)
    if args.dynamic:
        with smooth.open("w", encoding="ascii") as f:
            print("NDVDRIVE 2", args.first, len(poses), file=f)
            np.savetxt(f, poses, fmt="%.9f")
        print(smooth)


def prepare(args, folder):
    from depth_anything_3.api import DepthAnything3
    from neuraldrive.depth import MODEL, infer_metric_maps

    data = Dataset(args.root, args.scene, require_lidar=False)
    poses = trajectory(data, args.first, args.last)
    if not (MODEL/"model.safetensors").is_file():
        raise FileNotFoundError(MODEL)
    model = DepthAnything3.from_pretrained(str(MODEL.resolve())).to("cuda").eval()
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder/"drive.txt"
    # Keep the manifest unpublished until all its records are ready.
    manifest.unlink(missing_ok=True)
    for i in range(args.first, args.last+1):
        frame = data.frames[i-1]
        sky = {} if args.refine else None
        maps = infer_metric_maps(data, model, i, sky_masks=sky)
        results, images = prepare_views(data, frame, maps, args.depth_mode, refine=args.refine,
                                        align=args.align, sky_masks=sky)
        n = export_gaussians(folder/f"{i}.ndvg", data, frame, results, ground_history=8, images=images)
        print(f"frame={i} splats={n} lidar={sum(r.lidar_corrected for r in results.values())}"
              f" sky_pixels={sum(m.sum() for m in (sky or {}).values())}", flush=True)
    with manifest.open("w", encoding="ascii") as f:
        print("NDVDRIVE 1", args.first, len(poses), file=f)
        np.savetxt(f, poses, fmt="%.9f")
    distance = np.linalg.norm(np.diff(poses[:, 1:3], axis=0), axis=1).sum()
    print(f"{manifest} duration={poses[-1, 0]:.3f}s distance={distance:.2f}m")


def video(folder, viewer, smooth=False):
    import imageio_ffmpeg

    manifest = folder/("smooth.txt" if smooth else "drive.txt")
    suffix = "-smooth" if smooth else ""
    target = Path("outputs")/f"{folder.name}{suffix}.mp4"
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        raw = Path(temp)/"drive.rgba"
        subprocess.run([viewer, "--offscreen", "--drive", manifest, "--rgba", raw], check=True)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
                        "-f", "rawvideo", "-pixel_format", "rgba", "-video_size", "960x540",
                        "-framerate", "30", "-i", raw, "-c:v", "libx264", "-crf", "16",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", target], check=True)
    print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/nuscenes"))
    parser.add_argument("--scene", default=SCENE)
    parser.add_argument("--first", type=int, default=12)
    parser.add_argument("--last", type=int, default=28)
    parser.add_argument("--depth-mode", choices=MODES, default="auto")
    parser.add_argument("--refine", action="store_true", help="Use refined depth and adaptive Gaussians")
    parser.add_argument("--align", action="store_true", help="Align neighbouring depths and colours (includes --refine)")
    parser.add_argument("--temporal", action="store_true", help="Fuse an existing --align drive using past observations")
    parser.add_argument("--dynamic", action="store_true", help="Exclude motion candidates from temporal fusion")
    parser.add_argument("--smooth", action="store_true", help="Use motion-aware Vulkan transitions (includes --dynamic)")
    parser.add_argument("--video", action="store_true", help="Render an already prepared drive to MP4")
    parser.add_argument("--viewer", type=Path, default=Path("build/vs2022/Release/ndv_init.exe"))
    args = parser.parse_args()
    if not 1 <= args.first < args.last or args.last-args.first >= 24:
        parser.error("Select 2 to 24 consecutive keyframes in one scene")
    args.dynamic |= args.smooth
    args.temporal |= args.dynamic
    args.align |= args.temporal
    args.refine |= args.align
    tag = args.depth_mode + ("-aligned" if args.align else "-refined" if args.refine else "")
    folder = Path("build")/f"drive-{args.scene}-{args.first:03d}-{args.last:03d}-{tag}"
    if args.temporal:
        source = folder
        folder = folder.with_name(folder.name+"-temporal"+("-dynamic" if args.dynamic else ""))
    if args.video:
        video(folder, args.viewer, args.smooth)
    elif args.temporal:
        stabilize(args, source, folder)
    else:
        prepare(args, folder)


if __name__ == "__main__":
    main()
