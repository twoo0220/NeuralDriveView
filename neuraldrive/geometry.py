"""Calibration, point clouds and CPU projection."""
import cv2 as cv
import json
import numpy as np

from neuraldrive.dataset import CHANNELS


def rotation(q):
    """nuScenes scalar-first quaternion, sensor to ego."""
    w, x, y, z = np.asarray(q) / np.linalg.norm(q)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * (w * skew + skew @ skew)


def camera_points(data, frame, name, image, z, scale, stride, edge_ratio, *, reference="LIDAR_TOP"):
    if image is None or z.shape != image.shape[:2] or not np.isfinite(z).all() or z.min() <= 0:
        raise ValueError(f"Invalid input: {name}")
    sampled = z[::stride, ::stride]
    keep = None
    if edge_ratio is not None:
        kernel = np.ones((9, 9), np.uint8)
        lo = cv.erode(z, kernel)[::stride, ::stride]
        hi = cv.dilate(z, kernel)[::stride, ::stride]
        mixed = (hi > lo * edge_ratio) & (np.minimum(sampled-lo, hi-sampled) > .15*(hi-lo))
        keep = ~mixed.ravel()
    y, x = np.mgrid[:z.shape[0]:stride, :z.shape[1]:stride]
    pixels = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size)))
    ext, k = data.camera(frame[reference], frame[name])
    rays = pixels @ np.linalg.inv(k).T
    xyz = rays * (sampled.reshape(-1,1) * scale)
    ego = apply(np.linalg.inv(ext), xyz)
    return ego.astype(np.float32), image[::stride,::stride].reshape(-1,3), keep


def dense(data, frame, maps, scores, stride, edge_ratio=None, *, reference="LIDAR_TOP", images=None):
    points, colors = [], []
    for name in CHANNELS:
        image = images[name] if images is not None else cv.imread(str(data.root / frame[name]["filename"]))
        scale = scores[name]["metric_calibrated"]["scale"] if scores else 1.
        p,c,keep = camera_points(data,frame,name,image,maps[name],scale,stride,edge_ratio,
                                 reference=reference)
        points.append(p if keep is None else p[keep])
        colors.append(c if keep is None else c[keep])
    return np.vstack(points), np.vstack(colors)


def export_cloud(path, data, frame, maps, scores, stride, *, reference, images=None):
    """Edge-filtered XYZ + RGB PLY, in the specified reference-time ego frame."""
    points, colors = dense(data, frame, maps, scores, stride, edge_ratio=1.25, reference=reference,
                           images=images)
    inside = inside_vehicle(points)
    save_ply(path, points[~inside], colors[~inside])
    return len(points)-int(inside.sum())


def inside_vehicle(points):
    """Exclude the vehicle body in rear-axle coordinates, keeping the ground."""
    return ((np.abs(points[:, 1]) < 1.15) & (points[:, 0] > -1.3)
            & (points[:, 0] < 4.) & (points[:, 2] > .1) & (points[:, 2] < 2.2))


def save_ply(path, points, colors):
    buf = np.empty(len(points), dtype=[("xyz","<f4",3),("rgb","u1",3)])
    buf["xyz"], buf["rgb"] = points, colors[:, ::-1]
    with path.open("wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n"
                 f"element vertex {len(buf)}\nproperty float x\nproperty float y\n"
                 "property float z\nproperty uchar red\nproperty uchar green\n"
                 "property uchar blue\nend_header\n").encode("ascii"))
        buf.tofile(f)


def lidar_samples(data, frame, depth, channel, *, cloud=None, return_pixels=False):
    row = frame[channel]
    matrix, k = data.camera(frame["LIDAR_TOP"], row)
    pts = apply(matrix, data.cloud(frame) if cloud is None else cloud)
    idx, pixels = project(pts, k, row["width"], row["height"])
    x, y = pixels.T
    z = pts[idx, 2]
    order = z.argsort()
    unique = order[np.unique(y[order]*row["width"] + x[order], return_index=True)[1]]
    ref = z[unique]
    pred = depth[y[unique], x[unique]]
    test = ((x[unique]//80 + y[unique]//80) % 2 == 1)
    if min(test.sum(), (~test).sum()) < 10:
        raise ValueError("Insufficient projected LiDAR coverage")
    if return_pixels:
        return ref, pred, test, pixels[unique]
    return ref, pred, test


def transform(record):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation(record["rotation"])
    matrix[:3, 3] = record["translation"]
    return matrix


def apply(matrix, xyz):
    return xyz @ matrix[:3, :3].T + matrix[:3, 3]


def project(points, intrinsic, width, height):
    idx = np.flatnonzero(points[:, 2] > 0.1)
    uvz = points[idx] @ intrinsic.T
    uv = np.rint(uvz[:, :2] / uvz[:, 2:]).astype(np.int32)
    inside = ((uv >= 0) & (uv < [width, height])).all(axis=1)
    return idx[inside], uv[inside]


def camera_matrices(reference_pose, capture_pose, calibration):
    """Reference-time ego -> global -> camera-time ego -> camera."""
    matrix = np.linalg.solve(capture_pose @ transform(calibration), reference_pose)
    return matrix, np.asarray(calibration["camera_intrinsic"])


class Dataset:
    def __init__(self, root, scene, *, require_lidar=True):
        self.root = root

        def table(key):
            return json.loads((root / "v1.0-mini" / (key + ".json")).read_text(encoding="utf-8"))

        scenes = {s["name"]: s for s in table("scene")}
        if scene not in scenes:
            raise ValueError("Available scenes: " + ", ".join(scenes))
        self.cal = {r["token"]: r for r in table("calibrated_sensor")}
        self.pose = {r["token"]: r for r in table("ego_pose")}
        channels = {r["token"]: r["channel"] for r in table("sensor")}
        samples = sorted((s for s in table("sample") if s["scene_token"] == scenes[scene]["token"]),
                         key=lambda s: s["timestamp"])
        groups = {s["token"]: {} for s in samples}
        self.lidar_rows = {}
        for row in table("sample_data"):
            if row["sample_token"] not in groups:
                continue
            sensor = channels[self.calibration(row)["sensor_token"]]
            if sensor == "LIDAR_TOP":
                self.lidar_rows[row["token"]] = row
            if row["is_key_frame"]:
                groups[row["sample_token"]][sensor] = row
        self.frames = list(groups.values())
        required = set(CHANNELS)
        if require_lidar:
            required.add("LIDAR_TOP")
        for frame in self.frames:
            if not required.issubset(frame):
                raise ValueError("Incomplete keyframe")

    def calibration(self, row):
        return self.cal[row["calibrated_sensor_token"]]

    def ego(self, row):
        return transform(self.pose[row["ego_pose_token"]])

    def cloud(self, frame, sweeps=1):
        row = frame["LIDAR_TOP"]
        reference = self.ego(row)
        clouds = []
        for i in range(sweeps):
            path = self.root / row["filename"]
            if path.stat().st_size % 20:
                raise ValueError("Incomplete LiDAR record")
            raw = np.fromfile(path, dtype="<f4").reshape(-1, 5)
            matrix = transform(self.calibration(row))
            if i:
                matrix = np.linalg.solve(reference, self.ego(row) @ matrix)
            clouds.append(apply(matrix, raw[:, :3]))
            prev = self.lidar_rows.get(row["prev"])
            if prev is None:
                break
            if prev["timestamp"] >= row["timestamp"] or prev["next"] != row["token"]:
                raise ValueError("Invalid LiDAR time sequence")
            row = prev
        return np.concatenate(clouds)

    def camera(self, reference, row):
        return camera_matrices(self.ego(reference), self.ego(row), self.calibration(row))


def colorize(data, frame, sweeps=1):
    xyz = data.cloud(frame, sweeps)
    colors = np.zeros((len(xyz), 3), np.uint8)
    best = np.full(len(xyz), -1.)
    overlay = None
    for channel in CHANNELS:
        row = frame[channel]
        image = cv.imread(str(data.root / row["filename"]))
        if image is None:
            raise ValueError("Cannot decode " + row["filename"])
        h, w = image.shape[:2]
        matrix, k = data.camera(frame["LIDAR_TOP"], row)
        points = apply(matrix, xyz)
        idx, pixels = project(points, k, w, h)
        depth = points[idx, 2]
        x, y = pixels.T
        if channel == "CAM_FRONT":
            overlay = image.copy()
            # Near points are red, far points blue. Saturate beyond 60 m.
            lut = cv.applyColorMap(np.arange(256, dtype=np.uint8), cv.COLORMAP_TURBO)[:, 0]
            bins = np.clip(245 - depth * 4, 10, 245).astype(int)
            for j in depth.argsort()[::-1]:
                cv.circle(overlay, tuple(pixels[j]), 3, lut[bins[j]].tolist(), -1, cv.LINE_AA)
            front_count = len(idx)
        # Keep the nearest return per image pixel, then prefer the most frontal observation.
        flat = y*w + x
        order = depth.argsort()
        take = order[np.unique(flat[order], return_index=True)[1]]
        score = depth / np.linalg.norm(points[idx], axis=1)
        take = take[score[take] > best[idx[take]]]
        best[idx[take]] = score[take]
        colors[idx[take]] = image[y[take], x[take]]
    valid = best >= 0
    print(f"points={len(xyz)} front={front_count} colored={valid.sum()}")
    return overlay, xyz[valid], colors[valid]


def viewpoint(eye, target):
    forward = np.asarray(target, float) - eye
    if np.linalg.norm(forward[:2]) < 1e-6:
        raise ValueError("Eye and target need different horizontal positions")
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    basis = np.stack([right, np.cross(forward, right), forward])
    k = np.array([[550., 0, 479.5], [0, 550., 269.5], [0, 0, 1]])
    return basis, k


def virtual(xyz, colors, eye, target, radius=2, *, return_depth=False):
    basis, k = viewpoint(eye, target)
    points = (xyz - eye) @ basis.T
    idx, pixels = project(points, k, 960, 540)
    # Rank far to near. A maximum filter gives the closest point in each splat.
    order = points[idx, 2].argsort()[::-1]
    ranks = np.zeros((540, 960), np.float32)
    x, y = pixels[order].T
    np.maximum.at(ranks, (y, x), np.arange(1, len(idx)+1))
    size = 2*radius+1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    visible = cv.dilate(ranks, kernel).astype(int)
    palette = np.vstack([np.array([[24, 17, 12]], np.uint8), colors[idx[order]]])
    if return_depth:
        return palette[visible], np.r_[0., points[idx[order], 2]][visible]
    return palette[visible], (visible == 0).astype(np.uint8)*255
