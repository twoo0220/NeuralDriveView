"""Recover nearby road colour from earlier camera views of the same scene."""
import cv2 as cv
import numpy as np

from neuraldrive.dataset import CHANNELS
from neuraldrive.depth_input import REFERENCE


PITCH = .02  # metres
RADIUS = 6.5
# Conservative nuScenes rear camera crop. The recording vehicle appears at
# the bottom of the frame and would otherwise be projected onto the road.
REAR_LIMIT = .94


def _observe(data, target, prior, homogeneous, start):
    """For each ground cell, pick one camera per keyframe, favouring central pixels."""
    color = np.zeros((len(homogeneous), 3), np.uint8)
    quality = np.zeros(len(homogeneous), np.float32)
    seconds = np.zeros(len(homogeneous), np.float32)
    for name in CHANNELS:
        row = prior[name]
        if not max(start, target["timestamp"]-5_000_000) <= row["timestamp"] < target["timestamp"]:
            continue
        ext, k = data.camera(target, row)
        # World plane Z=0 in the current rear-axle frame -> prior camera.
        h = (k @ ext[:3, [0, 1, 3]]).astype(np.float32)
        uvz = homogeneous @ h.T
        ids = np.flatnonzero((uvz[:, 2] > 1.) & (uvz[:, 2] < 15.))
        uv = uvz[ids, :2] / uvz[ids, 2:]
        size = np.array([row["width"], row["height"]], np.float32)
        inside = ((uv >= 4) & (uv < size-4)).all(axis=1)
        if name == "CAM_BACK":
            inside &= uv[:, 1] < REAR_LIMIT*size[1]
        uv, ids = uv[inside], ids[inside]
        # Prefer closer views and avoid camera seams. Never count two
        # overlapping cameras at the same time as independent evidence.
        score = (1 - .45*np.square(2*uv[:, 0]/size[0]-1)) / uvz[ids, 2]
        take = score > quality[ids]
        if not take.any():
            continue
        image = cv.imread(str(data.root / row["filename"]))
        if image is None or image.shape[:2] != (row["height"], row["width"]):
            continue
        ids = ids[take]
        # remap uses signed 16-bit image dimensions. Sample in short rows.
        xy = uv[take]
        for i in range(0, len(ids), 16384):
            sl = slice(i, i+16384)
            color[ids[sl]] = cv.remap(image, xy[sl, None, :], None, cv.INTER_LINEAR)[:, 0]
        quality[ids] = score[take]
        seconds[ids] = (row["timestamp"]-start)*1e-6
    return color, quality, seconds


def _consensus(observations, positions):
    """Prefer the best-supported observed colour. Reject single-view evidence."""
    colors, quality, times = (np.stack(a) for a in zip(*observations))
    valid = quality > 0
    support = np.zeros_like(quality, dtype=np.uint8)
    for i, pos in enumerate(positions):
        for j in range(i):
            if np.linalg.norm(pos - positions[j]) < .6:
                continue
            agree = valid[i] & valid[j] & (cv.absdiff(colors[i], colors[j]).max(axis=1) <= 24)
            support[i] += agree
            support[j] += agree
    best = np.argmax(support + quality, axis=0)
    ids = np.flatnonzero(support.max(axis=0))
    pick = best[ids], ids
    # Downweight isolated matching pairs when other views disagree.
    votes = support[pick]
    weight = np.minimum(.55+.1*votes, .85)
    weight[(valid[:, ids].sum(axis=0) >= 5) & (votes == 1)] = .4
    return ids, colors[pick], times[pick], weight


def ground_samples(data, frame, history, start, axle_offset):
    """Return midpoint XY, sampled BGR, capture seconds and reliability."""
    target = frame[REFERENCE]
    index = next(i for i, item in enumerate(data.frames) if item[REFERENCE]["token"] == target["token"])
    candidates = data.frames[max(0, index-history):index]
    if len(candidates) < 2:
        return None
    steps = int(RADIUS / PITCH)
    grid = np.arange(-steps, steps+1, dtype=np.float32)*PITCH
    x, y = np.meshgrid(grid, grid)
    inside = x*x+y*y <= RADIUS**2
    xy = np.column_stack((x[inside], y[inside]))
    homogeneous = np.column_stack((xy[:, 0]+axle_offset, xy[:, 1], np.ones(len(xy), np.float32)))
    observations, positions = [], []
    for prior in reversed(candidates):
        ref = prior[REFERENCE]
        if not 0 < target["timestamp"]-ref["timestamp"] <= 5_000_000:
            continue
        positions.append(data.ego(ref)[:2, 3])
        observations.append(_observe(data, target, prior, homogeneous, start))
    if len(observations) < 2:
        return None
    ids, colors, times, weight = _consensus(observations, positions)
    return xy[ids], colors, times, weight
