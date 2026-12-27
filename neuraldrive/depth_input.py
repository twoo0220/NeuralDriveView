"""DA3Metric-Large depth in metres with an optional, per-camera LiDAR scale."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from neuraldrive.dataset import CHANNELS
from neuraldrive.geometry import lidar_samples
from neuraldrive.refinement import guided_depth, local_scale

MODES = ("auto", "camera", "lidar")
REFERENCE = "CAM_FRONT"


class LidarUnavailable(ValueError):
    """No usable LiDAR measurement for this camera at this time."""


@dataclass(frozen=True)
class DepthResult:
    meters: np.ndarray
    scale: float
    lidar_corrected: bool
    reason: str
    confidence: np.ndarray
    refined: bool = False
    sky: np.ndarray | None = None


# Initial rendering weights, not calibrated probabilities. The 9x9 footprint
# and 1.25 depth ratio match the discontinuity filter in geometry.camera_points.
_KERNEL = np.ones((9, 9), dtype=np.uint8)
_CAMERA_WEIGHT = .85
_RELATIVE_SPAN = .25
_RELATIVE_ERROR = .15
_SIGMA = 2.
_PEAK = float(cv.getGaussianKernel(9, _SIGMA)[4, 0]**2)


def depth_confidence(meters, *, pixels=None, reference=None):
    """Weight positive, finite metric depth for splatting. Input is not modified.

    Optional pixels are unique (x,y) calibration points. Their camera-axis depths
    are compared with the already scaled map, never with the held-out samples.
    """
    low = cv.erode(meters, _KERNEL)
    high = cv.dilate(meters, _KERNEL)
    spread = (high - low) / low
    continuity = 1. / (1. + np.square(spread / _RELATIVE_SPAN))
    if pixels is None:
        return continuity * _CAMERA_WEIGHT

    x, y = pixels.T
    error = np.abs(meters[y, x] - reference) / reference
    agreement = 1. / (1. + np.square(error / _RELATIVE_ERROR))
    # Normalized convolution: a single sample has full influence at its centre.
    # Overlapping samples average their evidence instead of adding opacity.
    evidence = np.zeros((*meters.shape, 2), np.float32)
    evidence[y, x, 0] = 1.
    evidence[y, x, 1] = agreement - _CAMERA_WEIGHT
    cv.GaussianBlur(evidence, (9, 9), _SIGMA, dst=evidence, borderType=cv.BORDER_CONSTANT)
    correction = evidence[:, :, 1] / np.maximum(evidence[:, :, 0], _PEAK)
    return np.clip(continuity * (_CAMERA_WEIGHT + correction), 0., 1.)


def _scan(data, frame):
    row = frame.get("LIDAR_TOP")
    if not row:
        raise LidarUnavailable("no LiDAR record")
    try:
        cloud = data.cloud(frame)
    except (OSError, KeyError, ValueError, np.linalg.LinAlgError) as exc:
        raise LidarUnavailable(f"unreadable scan ({type(exc).__name__})") from exc
    if not cloud.size or not np.isfinite(cloud).all():
        raise LidarUnavailable("empty or non-finite scan")
    return cloud


def _correct(data, frame, name, depth, scan, max_skew_ms, refine, sky):
    row = frame["LIDAR_TOP"]
    timestamp = row.get("timestamp")
    if not isinstance(timestamp, int) or abs(timestamp-frame[name]["timestamp"]) > max_skew_ms*1000:
        raise LidarUnavailable("LiDAR timestamp missing or outside tolerance")
    try:
        ref, pred, test, pixels = lidar_samples(data, frame, depth, name, cloud=scan, return_pixels=True)
    except (ValueError, KeyError, np.linalg.LinAlgError) as exc:
        raise LidarUnavailable(f"invalid projection ({exc})") from exc
    # Keep the same calibration/evaluation split as the offline accuracy benchmark.
    calibration = ~test
    if sky is not None:
        calibration &= ~sky[pixels[:, 1], pixels[:, 0]]
        if calibration.sum() < 10:
            raise LidarUnavailable("insufficient non-sky calibration points")
    scale = float(np.median(ref[calibration]/pred[calibration]))
    if not np.isfinite(scale) or scale <= 0:
        raise LidarUnavailable("invalid scale")
    scaled = depth * scale
    if refine:
        scaled = local_scale(scaled, pixels[calibration], ref[calibration])
    if not np.isfinite(scaled).all() or scaled.min() <= 0:
        raise LidarUnavailable("invalid corrected depth")
    confidence = depth_confidence(scaled, pixels=pixels[calibration], reference=ref[calibration])
    if sky is not None:
        confidence[sky] = 0.
    reason = "LiDAR median scale + local refinement" if refine else "LiDAR median scale"
    return DepthResult(scaled, scale, True, reason, confidence, refine, sky)


def resolve_depth(data, frame, base_maps, mode="auto", *, max_skew_ms=100.,
                  refine=False, sky_masks=None, images=None):
    """Resolve one six-camera frame. Never feed corrected depths into this function.

    Camera mode bypasses scan access. Auto degrades per camera. Strict LiDAR mode
    fails the frame on any unusable channel. No calibration is reused across frames.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown depth mode: {mode}")
    if not np.isfinite(max_skew_ms) or max_skew_ms < 0:
        raise ValueError("Invalid LiDAR time tolerance")
    maps = {}
    for name in CHANNELS:
        row = frame[name]
        depth = np.asarray(base_maps[name], dtype=np.float32)
        if (depth.shape != (row["height"], row["width"]) or not depth.size
                or not np.isfinite(depth).all() or depth.min() <= 0):
            raise ValueError(f"Invalid DA3 depth for {name}")
        maps[name] = depth

    scan = None
    reason = "camera requested"
    if mode != "camera":
        try:
            scan = _scan(data, frame)
        except LidarUnavailable as exc:
            if mode == "lidar":
                raise
            reason = str(exc)

    results = {}
    for name, depth in maps.items():
        sky = None
        if refine:
            image = images[name] if images is not None else cv.imread(str(data.root / frame[name]["filename"]))
            depth = guided_depth(depth, image)
            if sky_masks is not None and name in sky_masks:
                sky = np.asarray(sky_masks[name], dtype=bool)
                if sky.shape != depth.shape:
                    raise ValueError(f"Invalid sky mask for {name}")
        if scan is not None:
            try:
                results[name] = _correct(data, frame, name, depth, scan, max_skew_ms, refine, sky)
                continue
            except LidarUnavailable as exc:
                if mode == "lidar":
                    raise LidarUnavailable(f"{name}: {exc}") from exc
                reason = str(exc)
        confidence = depth_confidence(depth)
        if sky is not None:
            confidence[sky] = 0.
        results[name] = DepthResult(depth, 1., False, reason, confidence, refine, sky)
    return results
