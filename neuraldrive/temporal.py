"""Fuse consecutive camera Gaussians in the current vehicle frame."""
import cv2 as cv
import numpy as np

from neuraldrive.dataset import CHANNELS
from neuraldrive.depth_input import REFERENCE
from neuraldrive.gaussian import HALF_WHEELBASE
from neuraldrive.geometry import apply, inside_vehicle


_CELL = 6


def _cells(size):
    return (size + _CELL-1)//_CELL


def _normals(records):
    """Local third axis rotated by the NDVG xyzw quaternion."""
    x, y, z, w = records[:, 4:8].T
    return np.column_stack((2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)))


def _project(points, matrix, width, height):
    # One cell per coarse sample, including the denser samples at edges.
    q = apply(matrix, points)
    z = q[:, 2]
    valid = ((z > 1) & (z < 60) & (q[:, 0] >= 0) & (q[:, 0] < width*z)
             & (q[:, 1] >= 0) & (q[:, 1] < height*z))
    ids = np.flatnonzero(valid)
    # Snap subpixel roundoff at the original integer sample locations.
    xy = np.floor(q[ids, :2]/z[ids, None] + .5).astype(np.int32)
    x, y = np.minimum(xy, [width-1, height-1]).T//_CELL
    return ids, y*_cells(width)+x, z[ids]


def _front(ids, cells, depths, size):
    """Keep the frontmost sample per sensor cell, including weak occluders."""
    nearest = np.full(size, np.inf, np.float32)
    np.minimum.at(nearest, cells, depths)
    front = depths == nearest[cells]
    index = np.full(size, -1, np.int32)
    index[cells[front]] = ids[front]
    return nearest, index


def _motion_mask(current, prior, prior_xyz, now, before, shape):
    """Locate coherent changes after ego compensation, including vacated regions."""
    z, index = now
    old_z, old_index = before
    both = (index >= 0) & (old_index >= 0)
    src, dst = index[both], old_index[both]
    # Approximate display intensities from linear RGB. Test the nearer
    # surface in the current ego frame, whether it appeared or disappeared.
    colour = np.max(np.abs(np.sqrt(current[src, 12:15])-np.sqrt(prior[dst, 12:15])), axis=1)
    depth = np.abs(z[both]-old_z[both])
    threshold = np.maximum(.4, .10*np.minimum(z[both], old_z[both]))
    change = np.zeros(len(z), np.uint8)
    height = np.where(z[both] < old_z[both], current[src, 2], prior_xyz[dst, 2])
    plausible = (height > .15) & (height < 4.2)
    change[both] = plausible & (((depth > threshold) & (colour > .08)) | (colour > .22))

    def votes(mask):
        return cv.boxFilter(mask.reshape(shape).astype(np.uint8), cv.CV_16U, (7, 7),
                            normalize=False, borderType=cv.BORDER_CONSTANT)

    support, changed = votes(both), votes(change)
    seeds = (changed >= 6) & (changed > .35*support)
    # Remove isolated responses, then cover low-texture interiors next to
    # the changed silhouette. Unobserved cells never vote for motion.
    core = cv.erode(seeds.astype(np.uint8), np.ones((3, 3), np.uint8))
    return cv.dilate(core, np.ones((11, 11), np.uint8)).ravel().astype(bool)


def _visible_pairs(current, prior_xyz, matrix, width, height, prior=None):
    shape = _cells(height), _cells(width)
    size = shape[0]*shape[1]
    nearest, index = _front(*_project(prior_xyz, matrix, width, height), size)
    new, cells, z = _project(current[:, :3], matrix, width, height)
    moving = np.empty(0, np.int32)
    if prior is not None:
        now = _front(new, cells, z, size)
        mask = _motion_mask(current, prior, prior_xyz, now, (nearest, index), shape)
        moving = new[mask[cells] & (current[new, 2] < 4.2)]
    delta = nearest[cells]-z
    keep = np.abs(delta) < np.minimum(.08*z, .8)
    return new[keep], index[cells[keep]], delta[keep]/z[keep], moving


def _blend(current, ids, normals, prior, old, old_normals, old_xyz, relative, age, confirmed):
    """Use prior surface planes without shifting samples along those planes."""
    a, b = current[ids], prior[old]
    n = normals[ids]
    cosine = np.abs(np.sum(n*old_normals[old], axis=1))
    # Compare approximately in display space but blend the stored linear RGB.
    rgb = a[:, 12:15]
    history = b[:, 12:15]
    difference = np.max(np.abs(np.sqrt(rgb)-np.sqrt(history)), axis=1)
    distance = np.sum((old_xyz[old]-a[:, :3])*n, axis=1)
    limit = np.clip(3*a[:, 9], .04, .32)
    valid = ((cosine > .65) & (difference < .20) & (np.abs(distance) < limit)
             & (a[:, 11] > .45) & (b[:, 11] > .45))
    # Attenuate history when appearance, orientation or depth disagree.
    trust = (cosine*b[:, 11]/(1+(difference/.14)**2+(relative/.06)**2))
    weight = np.minimum(.60, np.exp(-age/.95)*2*trust/(trust+a[:, 11]+1e-6))
    # Wait for three consistent observations before moving a centre. Limit
    # the displacement to one minor radius to protect thin structures.
    shift = np.clip(distance*weight, -a[:, 9], a[:, 9])*confirmed[old]
    xyz = a[:, :3] + shift[:, None]*n
    valid &= ~inside_vehicle(xyz + [HALF_WHEELBASE, 0, 0])
    take = ids[valid]
    current[take, :3] = xyz[valid]
    current[take, 12:15] = rgb[valid] + weight[valid, None]*(history[valid]-rgb[valid])
    return take


class TemporalFusion:
    """One scene per instance. Only the last fused camera layer is retained."""

    def __init__(self, data, *, dynamic=False):
        self.data = data
        self.dynamic = dynamic
        self.moving = None
        self.start = min(data.frames[0][n]["timestamp"] for n in CHANNELS)
        self.previous = None
        self.confirmed = None
        self.index = None

    def update(self, index, records):
        """Update current camera records in place. Index is zero based."""
        if not 0 <= index < len(self.data.frames):
            raise ValueError("Invalid scene frame index")
        frame = self.data.frames[index]
        ref = frame[REFERENCE]
        times = np.array([(frame[n]["timestamp"]-self.start)*1e-6 for n in CHANNELS], np.float32)
        if not np.isin(records[:, 15], times).all():
            raise ValueError("Camera timestamps do not match this frame")
        matched = np.zeros(len(records), bool)
        moving = np.zeros(len(records), bool)
        if self.previous is not None and self.index+1 == index:
            previous = self.data.frames[self.index]
            last = previous[REFERENCE]
            age = (ref["timestamp"]-last["timestamp"])*1e-6
            last_capture = max(previous[n]["timestamp"] for n in CHANNELS)
            if 0 < age <= .8 and last_capture < min(frame[n]["timestamp"] for n in CHANNELS):
                self._fuse(frame, records, times, last, age, matched, moving)
        self.previous = records.copy()
        self.confirmed = matched
        self.moving = moving
        self.index = index
        return int(matched.sum())

    def _fuse(self, frame, current, times, last, age, matched, moving):
        ref = frame[REFERENCE]
        prior = self.previous
        # Ego poses refer to the rear axle. NDVG centres refer to the midpoint.
        motion = np.linalg.solve(self.data.ego(ref), self.data.ego(last))
        motion[:3, 3] += HALF_WHEELBASE*motion[:3, 0]
        motion[0, 3] -= HALF_WHEELBASE
        motion = motion.astype(np.float32)
        old_xyz = apply(motion, prior[:, :3])
        old_normals = _normals(prior) @ motion[:3, :3].T
        normals = _normals(current)
        for name, seconds in zip(CHANNELS, times):
            # Equal capture times cannot identify a unique source lens.
            if np.count_nonzero(times == seconds) != 1:
                continue
            ids = np.flatnonzero(current[:, 15] == seconds)
            row = frame[name]
            ext, k = self.data.camera(ref, row)
            matrix = k @ ext[:3]
            matrix[:, 3] += HALF_WHEELBASE*matrix[:, 0]
            new, old, relative, candidates = _visible_pairs(
                current[ids], old_xyz, matrix.astype(np.float32), row["width"], row["height"],
                prior if self.dynamic else None)
            if self.dynamic:
                moving[ids[candidates]] = True
                # Keep moving samples in the depth buffer as occluders, but
                # never carry their colour or position into the next frame.
                use = ~moving[ids[new]] & ~self.moving[old]
                new, old, relative = new[use], old[use], relative[use]
            take = _blend(current, ids[new], normals, prior, old, old_normals, old_xyz,
                          relative, age, self.confirmed)
            matched[take] = True
