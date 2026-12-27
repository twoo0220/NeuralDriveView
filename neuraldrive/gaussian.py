"""Create surface-aligned Gaussians from a single synchronized set of depth maps."""
import struct

import cv2 as cv
import numpy as np

from neuraldrive.dataset import CHANNELS
from neuraldrive.depth_input import REFERENCE
from neuraldrive.geometry import apply, camera_points, inside_vehicle
from neuraldrive.ground import PITCH, REAR_LIMIT, ground_samples


HALF_WHEELBASE = 1.38  # metres, as in native/vehicle.h
HEADER = struct.Struct("<4sIII")
_srgb = np.arange(256, dtype=np.float32) / 255
_LINEAR = np.where(_srgb <= .04045, _srgb / 12.92, ((_srgb + .055) / 1.055)**2.4)


def _tangent(grid, axis):
    """One sample step. At a silhouette prefer the shorter one-sided difference."""
    steps = np.diff(grid, axis=axis)
    indices = np.arange(grid.shape[axis])
    left = steps.take(indices - 1, axis=axis, mode="clip")
    right = steps.take(indices, axis=axis, mode="clip")
    a = np.sum(left*left, axis=-1, keepdims=True)
    b = np.sum(right*right, axis=-1, keepdims=True)
    return np.where(a > 4*b, right, np.where(b > 4*a, left, (left + right)*.5)).reshape(-1, 3)


def _quaternions(x, y, z):
    """Convert right-handed basis columns to xyzw, including half turns."""
    # Each row of 4*q*q.T is a multiple of q. Pick the largest diagonal
    # to avoid dividing by a component near zero.
    xx, yx, zx = x.T
    xy, yy, zy = y.T
    xz, yz, zz = z.T
    diag = np.stack((1+xx-yy-zz, 1-xx+yy-zz, 1-xx-yy+zz, 1+xx+yy+zz), axis=1)
    i = diag.argmax(axis=1)
    q = np.empty_like(diag)
    for j, row in enumerate(((diag[:, 0], xy+yx, xz+zx, zy-yz),
                             (xy+yx, diag[:, 1], yz+zy, xz-zx),
                             (xz+zx, yz+zy, diag[:, 2], yx-xy),
                             (zy-yz, xz-zx, yx-xy, diag[:, 3]))):
        mask = i == j
        q[mask] = np.stack([v[mask] for v in row], axis=1)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _adaptive_samples(data, frame, name, image, result, stride, crop_rear):
    """Split detailed cells and estimate tangents from the same depth layer."""
    depth = result.meters
    h, w = depth.shape
    kernel = np.ones((9, 9), np.uint8)
    low = cv.erode(depth, kernel)
    high = cv.dilate(depth, kernel)
    span = high/low
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    contrast = cv.dilate(gray, kernel)-cv.erode(gray, kernel)
    detail = (span > 1.12) | ((span > 1.04) & (contrast > 55)) | (contrast > 110)
    # One decision per cell. No coincident full-size splat under its children.
    split = cv.dilate((detail & (depth < 45)).astype(np.uint8),
                      np.ones((stride, stride), np.uint8), anchor=(0, 0))
    y, x = np.mgrid[0:h:stride, 0:w:stride]
    dense = split[::stride, ::stride].astype(bool)
    half = stride//2
    ys, xs = y[dense], x[dense]
    y = np.concatenate((y[~dense], ys, ys, ys+half, ys+half))
    x = np.concatenate((x[~dense], xs, xs+half, xs, xs+half))
    step = np.full(len(y), stride, np.int32)
    step[(~dense).sum():] = half
    valid = (y < h) & (x < w)
    if crop_rear and name == "CAM_BACK":
        valid &= y < h*REAR_LIMIT
    y, x, step = y[valid], x[valid], step[valid]
    d = depth[y, x]
    lo, hi = low[y, x], high[y, x]
    # Reject unresolved mixed depths. A sharp silhouette with support on
    # only one side is still useful and gets a smaller footprint.
    mixed = (hi > 1.22*lo) & (np.minimum(d-lo, hi-d) > .16*(hi-lo))
    valid = ~mixed & (result.confidence[y, x] > 0)
    y, x, step, d = (a[valid] for a in (y, x, step, d))
    ext, k = data.camera(frame[REFERENCE], frame[name])
    pose = np.linalg.inv(ext).astype(np.float32)
    inv = np.linalg.inv(k).astype(np.float32)
    ray = np.column_stack((x, y, np.ones_like(x))).astype(np.float32) @ inv.T
    points = apply(pose, ray*d[:, None])

    def tangent(axis):
        dx, dy = (step, 0) if axis == 0 else (0, step)
        left = depth[np.maximum(y-dy, 0), np.maximum(x-dx, 0)]
        right = depth[np.minimum(y+dy, h-1), np.minimum(x+dx, w-1)]
        a, b = d-left, right-d
        # Discard directions crossing an occlusion. If neither matches,
        # use a fronto-parallel footprint at this pixel's own depth.
        use_a = (x >= dx) & (y >= dy) & (np.abs(a) < .07*d)
        use_b = (x+dx < w) & (y+dy < h) & (np.abs(b) < .07*d)
        if result.sky is not None:
            use_a &= ~result.sky[np.maximum(y-dy, 0), np.maximum(x-dx, 0)]
            use_b &= ~result.sky[np.minimum(y+dy, h-1), np.minimum(x+dx, w-1)]
        slope = np.where(use_a & use_b, (a+b)*.5, np.where(use_a, a, np.where(use_b, b, 0.)))
        delta = inv[:, axis]*(step.astype(np.float32)*d)[:, None] + ray*slope[:, None]
        return delta @ pose[:3, :3].T, use_a | use_b

    u, horizontal = tangent(0)
    v, vertical = tangent(1)
    edge = (span[y, x] > 1.12) | ~horizontal | ~vertical
    weight = result.confidence[y, x]
    # Limit anisotropy near discontinuities and in distant, weakly sampled areas.
    limit = np.where(edge, 2., np.where(d > 45, 3., 6.)).astype(np.float32)
    return points, image[y, x], weight, u, v, limit


def _uniform_samples(data, frame, name, image, result, stride, crop_rear):
    points, bgr, keep = camera_points(data, frame, name, image, result.meters, 1., stride,
                                      edge_ratio=1.25, reference=REFERENCE)
    weights = result.confidence[::stride, ::stride]
    if crop_rear and name == "CAM_BACK":
        keep.reshape(weights.shape)[np.arange(len(weights))*stride >= image.shape[0]*REAR_LIMIT] = False
    grid = points.reshape(*weights.shape, 3)
    if min(weights.shape) < 2:
        raise ValueError("Need at least two depth samples on each axis")
    u, v = _tangent(grid, 1), _tangent(grid, 0)
    return points, bgr, weights.ravel()*keep, u, v, 8.


def camera_gaussians(data, frame, name, image, result, stride, seconds, *, crop_rear=False):
    sample = _adaptive_samples if result.refined else _uniform_samples
    points, bgr, weights, u, v, limit = sample(data, frame, name, image, result, stride, crop_rear)
    normal = np.cross(u, v)
    area = np.linalg.norm(normal, axis=1)
    keep = ~inside_vehicle(points) & (weights > 0) & (area > 1e-10)
    u, v = u[keep], v[keep]
    z = normal[keep] / area[keep, None]

    # Diagonalize the 2x2 Gram matrix of the local surface Jacobian.
    # Its singular lengths are the major/minor spacings in metres.
    angle = .5*np.arctan2(2*np.sum(u*v, axis=1), np.sum(u*u-v*v, axis=1))
    major = u*np.cos(angle[:, None]) + v*np.sin(angle[:, None])
    length = np.linalg.norm(major, axis=1)
    x = major / length[:, None]
    y = np.cross(z, x)
    # Limit streaks where depth jumps or the surface is almost edge-on.
    minor = np.clip(.85*area[keep]/length, .003, .45)
    record = np.empty((len(x), 16), dtype="<f4")
    record[:, :3] = points[keep]
    record[:, 0] -= HALF_WHEELBASE
    record[:, 3] = .96
    record[:, 4:8] = _quaternions(x, y, z)
    ratio = limit[keep] if result.refined else limit
    record[:, 8] = np.clip(.85*length, minor, np.minimum(ratio*minor, .6))
    if result.refined:
        # Preserve some of the lost footprint across a clipped major axis.
        # Widen the smaller axes without re-extending along the discontinuity.
        loss = np.maximum(1., .85*length/record[:, 8])
        width = np.minimum(1.45, np.sqrt(loss))
        minor = np.minimum(record[:, 8], np.minimum(.45, minor*width))
    record[:, 9] = minor
    record[:, 10] = (.45 if result.refined else .22)*minor
    record[:, 11] = weights[keep]
    record[:, 12:15] = _LINEAR[bgr[keep, ::-1]]
    record[:, 15] = seconds
    if not np.isfinite(record).all() or seconds < 0:
        raise ValueError(f"Invalid Gaussian data for {name}")
    return record


def ground_gaussians(data, frame, history, start):
    samples = ground_samples(data, frame, history, start, HALF_WHEELBASE)
    if samples is None:
        return np.empty((0, 16), dtype="<f4")
    xy, bgr, times, weight = samples
    records = np.zeros((len(xy), 16), dtype="<f4")
    records[:, :2] = xy
    records[:, 3] = .96
    records[:, 7] = 1.  # identity rotation on the local ground plane
    records[:, 8:11] = [PITCH*.9, PITCH*.9, PITCH*.12]
    records[:, 11] = weight
    records[:, 12:15] = _LINEAR[bgr[:, ::-1]]
    records[:, 15] = times
    return records


def export_gaussians(path, data, frame, results, stride=6, *, ground_history=0, images=None):
    """NDVG v2 adds a ground count and a static prefix to the v1 array."""
    start = min(data.frames[0][n]["timestamp"] for n in CHANNELS)
    ground = ground_gaussians(data, frame, ground_history, start) if ground_history else ()
    chunks = []
    for name in CHANNELS:
        row = frame[name]
        image = images[name] if images is not None else cv.imread(str(data.root / row["filename"]))
        chunks.append(camera_gaussians(data, frame, name, image, results[name], stride,
                                       (row["timestamp"] - start)*1e-6, crop_rear=len(ground) > 0))
    count = sum(map(len, chunks))
    if not count or count + len(ground) > 2**21:
        raise ValueError("Empty scene or more than 128 MiB of Gaussian records")
    with path.open("wb") as f:
        if ground_history:
            count += len(ground)
            f.write(HEADER.pack(b"NDVG", 2, 64, count))
            f.write(struct.pack("<I", len(ground)))
            ground.tofile(f)
        else:
            f.write(HEADER.pack(b"NDVG", 1, 64, count))
        for records in chunks:
            records.tofile(f)
    return count
