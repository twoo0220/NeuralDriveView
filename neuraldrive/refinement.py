"""Edge-guided depth cleanup and bounded local LiDAR residual correction."""
import cv2 as cv
import numpy as np


def _difference(a, b):
    b0, b1, b2 = cv.split(cv.absdiff(a, b))
    return cv.max(cv.max(b0, b1), b2).astype(np.float32)


def guided_depth(depth, bgr):
    """Smooth within surfaces and resolve colour-supported transition pixels."""
    if bgr is None or bgr.shape != (*depth.shape, 3) or bgr.dtype != np.uint8:
        raise ValueError("Expected a matching uint8 BGR image")
    # Smooth log Z so the range threshold is relative, even in the distance.
    z = cv.log(depth)
    height, width = z.shape
    radius = 8
    padded = cv.copyMakeBorder(z, radius, radius, radius, radius, cv.BORDER_REPLICATE)
    rgb = cv.copyMakeBorder(bgr, radius, radius, radius, radius, cv.BORDER_REPLICATE)

    def sample(dx, dy):
        x, y = radius+dx, radius+dy
        return padded[y:y+height, x:x+width], rgb[y:y+height, x:x+width]

    total, norm = 2*z, np.full_like(z, 2.)
    for dx, dy in ((-3, 0), (3, 0), (0, -3), (0, 3)):
        neighbor, color = sample(dx, dy)
        weight = cv.exp(-np.square((neighbor-z)/.055) - np.square(_difference(bgr, color)/28))
        total += weight*neighbor
        norm += weight
    filtered = total/norm

    # A smooth ramp between two separate surfaces can turn into a long
    # splat. Only snap when the pixel clearly resembles one of the two sides.
    best = np.full_like(z, 18.)
    for dx, dy in ((radius, 0), (0, radius)):
        a, ca = sample(-dx, -dy)
        b, cb = sample(dx, dy)
        inner_a, _ = sample(-dx//2, -dy//2)
        inner_b, _ = sample(dx//2, dy//2)
        gap = np.abs(a-b)
        mixed = (gap > .24) & (z > np.minimum(a,b)+.12*gap) & (z < np.maximum(a,b)-.12*gap)
        # Beyond a 2:1 split, a wrong side assignment is too costly. Leave
        # uncertain transition samples for the Gaussian rejection mask.
        stable = (gap < np.log(2.)) & (np.abs(inner_a-a) < .05) & (np.abs(inner_b-b) < .05)
        da, db = _difference(bgr, ca), _difference(bgr, cb)
        margin = np.abs(da-db)
        take = mixed & stable & (np.minimum(da,db) < 28) & (margin > best)
        filtered[take] = np.where(da < db, a, b)[take]
        best[take] = margin[take]
    return cv.exp(filtered)


def local_scale(depth, pixels, reference):
    """Interpolate calibration-only log residuals in (x, y, log depth)."""
    x, y = pixels.T
    pred = depth[y, x]
    residual = np.log(reference/pred)
    good = np.abs(residual) < .42
    if good.sum() < 4:
        return depth
    # Splat into overlapping range bands. Separated surfaces at adjacent
    # pixels should not receive each other's distance correction.
    cell, band = 16, .25
    h, w = depth.shape
    grid = ((h+cell-1)//cell, (w+cell-1)//cell)
    coord = cv.log(depth)/band
    source = coord[y[good], x[good]]
    ix, iy = x[good]//cell, y[good]//cell
    r = residual[good].astype(np.float32)
    correction = np.zeros_like(depth)
    levels = np.floor(source)
    for j in np.union1d(levels, levels+1):
        weight = np.maximum(1.-np.abs(source-j), 0.)
        bins = np.zeros((*grid, 3), np.float32)
        np.add.at(bins, (iy, ix), np.stack((weight, weight*r, weight*r*r), axis=1))
        sums = cv.GaussianBlur(bins, (17, 17), 3., borderType=cv.BORDER_CONSTANT)
        count, delta, square = cv.split(sums)
        mean = delta/np.maximum(count, 1e-6)
        variance = np.maximum(square/np.maximum(count, 1e-6) - mean**2, 0.)
        reliability = np.clip((count-.055)/.18, 0., 1.) / (1.+variance/.012)
        field = cv.resize(np.clip(mean, -.18, .18)*reliability, (grid[1]*cell, grid[0]*cell))
        correction += np.maximum(1.-np.abs(coord-j), 0.) * field[:h, :w]
    return depth * cv.exp(correction)
