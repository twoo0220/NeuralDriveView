"""Single-keyframe consistency for neighbouring nuScenes cameras."""
from dataclasses import dataclass, replace

import cv2 as cv
import numpy as np

from neuraldrive.dataset import CHANNELS
from neuraldrive.depth_input import REFERENCE, resolve_depth


_RING = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_BACK_LEFT",
         "CAM_BACK", "CAM_BACK_RIGHT", "CAM_FRONT_RIGHT")
_STEP = 3


@dataclass
class _Match:
    source: str
    target: str
    x: np.ndarray
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    relative: np.ndarray
    weight: np.ndarray


def _project(a, b, cameras, results, timing, offset):
    """Compare both Z maps in camera b, checking the return ray in camera a."""
    ext, k = cameras[a]
    other, intrinsic = cameras[b]
    transform = other @ np.linalg.inv(ext)
    src, dst = results[a], results[b]
    h, w = src.meters.shape
    y, x = np.mgrid[offset:h:_STEP, offset:w:_STEP].reshape(2, -1)
    z = src.meters[y, x]
    valid = (z > 1) & (z < 70) & (src.confidence[y, x] > .4)
    x, y, z = x[valid], y[valid], z[valid]
    rays = np.column_stack((x, y, np.ones(len(z)))) @ np.linalg.inv(k).T
    xyz = rays*z[:, None]
    points = xyz @ transform[:3, :3].T + transform[:3, 3]
    q = points @ intrinsic.T
    h, w = dst.meters.shape
    u, v = np.rint(q[:, :2] / np.maximum(q[:, 2:], 1)).astype(np.int32).T
    inside = ((q[:, 2] > 1) & (q[:, 2] < 70) &
              (u >= 0) & (v >= 0) & (u < w) & (v < h))
    u, v, predicted = u[inside], v[inside], q[inside, 2]
    measured = dst.meters[v, u]
    # Reject both occlusions and disocclusions. Scaling the projected ray
    # around b's optical centre gives the measured point in a's coordinates.
    centre = np.linalg.inv(transform)[:3, 3]
    back = centre + (xyz[inside]-centre)*(measured/predicted)[:, None]
    x, y, z = x[inside], y[inside], z[inside]
    pixel = back @ k.T
    dx, dy = (pixel[:, :2] / np.maximum(pixel[:, 2:], .1)).T
    error = np.hypot(dx-x, dy-y)
    usable = ((dst.confidence[v, u] > .4) & (back[:, 2] > 1) & (error < 5)
              & (np.abs(predicted-measured) < np.minimum(.1*predicted, 1.5)))
    weight = timing*dst.confidence[v, u]/(1 + (error/4)**2)
    return _Match(a, b, x[usable], y[usable], u[usable], v[usable],
                  (back[usable, 2]/z[usable]-1), weight[usable])


def _matches(frame, cameras, results, offset=_STEP//2):
    for a, b in zip(_RING, _RING[1:]+_RING[:1]):
        skew = abs(frame[a]["timestamp"]-frame[b]["timestamp"])*1e-3
        if skew > 50:
            continue
        timing = 1/(1+(skew/40)**2)
        for source, target in ((a, b), (b, a)):
            match = _project(source, target, cameras, results, timing, offset)
            if len(match.x):
                yield match


def _colors(images, m):
    return (images[m.source][m.y, m.x].astype(np.float32),
            images[m.target][m.v, m.u].astype(np.float32))


def _balance(images, matches):
    # Log-odds offsets preserve black and white. A weak prior fixes the
    # exposure origin independently in each connected group of cameras.
    eye = np.eye(len(CHANNELS))
    rows = list(.25*eye)
    offsets = list(np.zeros((len(CHANNELS), 3)))
    for m in matches:
        a, b = _colors(images, m)
        mid = ((np.minimum(a, b) > 10) & (np.maximum(a, b) < 245)).all(axis=1)
        if mid.sum() < 64:
            continue
        a, b = a[mid], b[mid]
        delta = np.log(b*(255-a)/(a*(255-b)))
        median = np.median(delta, axis=0)
        scatter = np.median(np.abs(delta-median))
        weight = np.sqrt(min(1., len(a)/400)*m.weight[mid].mean()/(1+(scatter/.35)**2))
        rows.append(weight*(eye[CHANNELS.index(m.source)]-eye[CHANNELS.index(m.target)]))
        offsets.append(weight*median)
    gains = np.exp(np.clip(np.linalg.lstsq(rows, offsets, rcond=None)[0], -.85, .85))
    corrected = {}
    for name, gain in zip(CHANNELS, gains):
        i = np.arange(256)[:, None]
        lut = np.rint(255*i*gain/(255-i+i*gain)).astype(np.uint8)
        corrected[name] = cv.LUT(images[name], lut.reshape(256, 1, 3))
    return corrected


def align_views(frame, cameras, results, images):
    """Solve once from the original observations, independent of update order."""
    matches = list(_matches(frame, cameras, results))
    balanced = _balance(images, matches)
    aligned = dict(results)
    for name, result in results.items():
        h, w = result.meters.shape
        shape = ((h+_STEP-1)//_STEP, (w+_STEP-1)//_STEP)
        total, weight = np.zeros((2, *shape), np.float32)
        for m in matches:
            if m.source != name:
                continue
            a, b = _colors(balanced, m)
            difference = np.mean(np.abs(a-b), axis=1)
            trust = m.weight/(1+(difference/28)**2)
            cell = m.y//_STEP, m.x//_STEP
            total[cell] += m.relative*trust
            weight[cell] += trust
        if not weight.any():
            continue
        # Each source cell has at most one sample per neighbour. Smooth
        # within supported regions and leave low-confidence boundaries alone.
        confidence = result.confidence
        supported = (weight > 0).astype(np.uint8)
        own = confidence[_STEP//2::_STEP, _STEP//2::_STEP]
        weight[:own.shape[0], :own.shape[1]] += own
        change = cv.GaussianBlur(total, (3, 3), 0)/np.maximum(cv.GaussianBlur(weight, (3, 3), 0), .1)
        change = np.where(supported, np.clip(change, -.04, .04), 0)
        size = shape[1]*_STEP, shape[0]*_STEP
        field = cv.resize(change, size)[:h, :w]
        support = cv.resize(supported, size, interpolation=cv.INTER_NEAREST)[:h, :w]
        field[(confidence <= .4) | (support == 0)] = 0
        aligned[name] = replace(result, meters=result.meters*(1+field))
    return aligned, balanced


def prepare_views(data, frame, maps, mode, *, refine, align, sky_masks, max_skew_ms=100.):
    """Share source images between depth refinement, alignment and export."""
    images = None
    if refine or align:
        images = {n: cv.imread(str(data.root / frame[n]["filename"])) for n in CHANNELS}
    results = resolve_depth(data, frame, maps, mode, refine=refine or align, images=images,
                            sky_masks=sky_masks, max_skew_ms=max_skew_ms)
    if align:
        cameras = {n: data.camera(frame[REFERENCE], frame[n]) for n in CHANNELS}
        return align_views(frame, cameras, results, images)
    return results, images
