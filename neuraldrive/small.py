"""Pose-conditioned DA3-Small for one nuScenes surround camera batch."""
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from neuraldrive.dataset import GRID
from neuraldrive.geometry import camera_matrices

MODEL = Path("weights/da3-small")


@dataclass(frozen=True)
class DepthMaps:
    """Six maps in GRID order, with intrinsics at depth resolution."""
    depth: torch.Tensor
    intrinsics: np.ndarray
    confidence: torch.Tensor | None
    sky: torch.Tensor | None
    scale: float
    rgb: torch.Tensor  # same pixels as the network input, uint8 HWC per camera

    def record_stream(self, stream):
        """Keep CUDA storage alive for asynchronous work on a consumer stream."""
        for tensor in (self.depth, self.confidence, self.sky, self.rgb):
            if tensor is not None:
                tensor.record_stream(stream)


def prepare(images, cameras, pool=None):
    # Match DA3 upper_bound_resize at 336, including the second 14-pixel
    # patch resize. Reduce the BGR images before changing channel order.
    rgb = np.empty((len(GRID), 196, 336, 3), np.uint8)
    extrinsics, intrinsics = (np.array(x, np.float32) for x in zip(*(cameras[n] for n in GRID)))

    def resize(i):
        name = GRID[i]
        image = images[name]
        if image.shape != (900, 1600, 3) or image.dtype != np.uint8:
            raise ValueError(f"Expected 1600x900 uint8 BGR for {name}")
        small = cv.resize(image, (336, 189), interpolation=cv.INTER_AREA)
        cv.cvtColor(cv.resize(small, (336, 196), interpolation=cv.INTER_CUBIC),
                    cv.COLOR_BGR2RGB, dst=rgb[i])

    if pool is None:
        for i in range(len(GRID)):
            resize(i)
    else:
        # Each worker writes its own slice. Drain futures to propagate errors.
        list(pool.map(resize, range(len(GRID))))
    intrinsics[:, :2] *= 336 / 1600
    intrinsics[:, 1] *= 196 / 189
    return rgb, extrinsics, intrinsics


class DepthPredictor:
    def warmup(self, replay):
        # Use static rig calibration and blank images only, before starting the clock.
        identity = np.eye(4)
        cameras = {n: camera_matrices(identity, identity, replay.cal[
            replay.streams[n][0]["calibrated_sensor_token"]]) for n in GRID}
        blank = dict.fromkeys(GRID, np.zeros((900, 1600, 3), np.uint8))
        for _ in range(2):
            self(blank, cameras)


class SmallDepth(DepthPredictor):
    """One CUDA stream, one in-flight forward pass, no device-wide barrier."""

    def __init__(self, path=MODEL, *, pool=None):
        if not all((path / f).is_file() for f in ("config.json", "model.safetensors")):
            raise FileNotFoundError(f"Missing local DA3-Small weights in {path}")
        if not torch.cuda.is_available():
            raise RuntimeError("DA3-Small streaming requires CUDA PyTorch")
        from depth_anything_3.api import DepthAnything3
        self.pool = pool
        self.stream = torch.cuda.Stream()
        with torch.cuda.stream(self.stream):
            self.model = DepthAnything3.from_pretrained(str(path.resolve()), local_files_only=True)
            self.model.to("cuda").eval()
            self.mean = torch.tensor([.485, .456, .406], device="cuda")[:, None, None]
            self.std = torch.tensor([.229, .224, .225], device="cuda")[:, None, None]

    @torch.inference_mode()
    def __call__(self, images, cameras):
        from depth_anything_3.utils.pose_align import align_poses_umeyama
        rgb, ext, k = prepare(images, cameras, self.pool)
        with torch.cuda.stream(self.stream):
            colors = torch.from_numpy(rgb).cuda()
            x = colors.permute(0, 3, 1, 2).contiguous().float()
            x = x.div_(255).sub_(self.mean).div_(self.std)
            poses = self.model._normalize_extrinsics(torch.from_numpy(ext).cuda()[None])
            raw = self.model(x[None], poses, torch.from_numpy(k).cuda()[None], export_feat_layers=[])
            # Same scale convention as DA3.inference(align_to_input_ext_scale=True).
            # Only the six estimated poses need a host copy for Sim(3) alignment.
            estimated = raw["extrinsics"][0].cpu().numpy()
            _, _, scale = align_poses_umeyama(estimated, ext)
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("Invalid DA3 pose scale")
            depth = (raw["depth"][0].squeeze(-1).float() / float(scale)).contiguous()
            conf = raw.get("depth_conf")
            sky = raw.get("sky")
            maps = DepthMaps(depth, k, None if conf is None else conf[0],
                             None if sky is None else sky[0] >= .5, float(scale), colors)
            # This scalar read also waits for all map writes on the worker stream.
            if depth.shape != (len(GRID), 196, 336) or not (torch.isfinite(depth) & (depth > 0)).all().item():
                raise ValueError("Invalid DA3 depth maps")
            return maps
