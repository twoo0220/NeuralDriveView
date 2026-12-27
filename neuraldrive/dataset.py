"""Scene metadata and camera synchronization."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np


CHANNELS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
            "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


def load_scene(root, name, channels=CHANNELS):
    streams, cal, _ = load_camera_streams(root, name, channels)
    return streams, cal


class CameraCatalog:
    """One metadata index per dataset. Never cache images or replay state."""

    def __init__(self, root):
        self.root = Path(root)
        self.tables = {}
        self.scenes = {r["name"]: r for r in self.table("scene").values()}

    def names(self):
        return sorted(self.scenes)

    def table(self, key):
        if key in self.tables:
            return self.tables[key]
        path = self.root / "v1.0-mini" / f"{key}.json"
        try:
            rows = {r["token"]: r for r in json.loads(path.read_text(encoding="utf-8"))}
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Cannot read {path}: {exc}") from exc
        self.tables[key] = rows
        return rows

    def load(self, name, channels=CHANNELS):
        return _camera_streams(self, name, channels)


def load_camera_streams(root, name, channels=CHANNELS):
    """All keyframes and sweeps of one scene, including capture-time poses."""
    return CameraCatalog(root).load(name, channels)


def _camera_streams(catalog, name, channels):
    root, scenes, table = catalog.root, catalog.scenes, catalog.table
    if name not in scenes:
        raise SystemExit("Available scenes: " + ", ".join(scenes))
    scene = scenes[name]
    samples = {k for k, v in table("sample").items() if v["scene_token"] == scene["token"]}
    sensors = table("sensor")
    cal = table("calibrated_sensor")
    poses = table("ego_pose")
    streams = {c: [] for c in channels}
    for row in table("sample_data").values():
        if row["sample_token"] not in samples:
            continue
        params = cal[row["calibrated_sensor_token"]]
        channel = sensors[params["sensor_token"]]["channel"]
        if channel not in streams:
            continue
        path = root / row["filename"]
        if not path.is_file():
            raise SystemExit(f"Missing frame: {path}")
        pose = poses[row["ego_pose_token"]]
        if pose["timestamp"] != row["timestamp"]:
            raise ValueError(f"Pose timestamp mismatch: {path}")
        streams[channel].append(row)

    for channel, rows in streams.items():
        rows.sort(key=lambda r: r["timestamp"])
        if len(rows) < 2 or sum(r["is_key_frame"] for r in rows) != scene["nbr_samples"]:
            raise ValueError(f"Incomplete stream: {channel}")
        for a, b in zip(rows, rows[1:]):
            if (a["next"] != b["token"] or b["prev"] != a["token"]
                    or a["timestamp"] >= b["timestamp"]):
                raise ValueError(f"Broken sequence: {channel}")
        for key in {r["calibrated_sensor_token"] for r in rows}:
            p = cal[key]
            k = np.asarray(p["camera_intrinsic"])
            q, t = np.asarray(p["rotation"]), np.asarray(p["translation"])
            if not (k.shape == (3, 3) and np.isfinite(k).all()
                    and k[0, 0] > 0 and k[1, 1] > 0 and np.allclose(k[2], [0, 0, 1])
                    and q.shape == (4,) and np.isclose(np.linalg.norm(q), 1)
                    and t.shape == (3,) and np.isfinite(t).all()):
                raise ValueError(f"Invalid calibration: {channel}")
    return streams, cal, poses


def align(streams):
    """Match independently within one scene. Ties prefer the earlier frame."""
    ref = np.array([r["timestamp"] for r in streams["CAM_FRONT"]])
    matches = {}
    for channel, rows in streams.items():
        times = np.array([r["timestamp"] for r in rows])
        right = np.searchsorted(times, ref).clip(1, len(times) - 1)
        idx = np.where(ref - times[right-1] <= times[right] - ref, right-1, right)
        matches[channel] = idx, (times[idx] - ref) / 1000
    return matches


GRID = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
        "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")


SCENE = "scene-0061"


def annotations(root):
    def table(name):
        return json.loads((root/"v1.0-mini"/(name+".json")).read_text(encoding="utf-8"))
    categories = {r["token"]:r["name"] for r in table("category")}
    moving = {r["token"] for r in table("instance")
              if categories[r["category_token"]].startswith(("vehicle.", "human.", "animal"))}
    boxes = defaultdict(list)
    for row in table("sample_annotation"):
        if row["instance_token"] in moving:
            boxes[row["sample_token"]].append(row)
    return boxes


def output_root(cuda):
    return Path("outputs/cuda" if cuda else "outputs")


def sequence_frames(folder):
    """Check all keyframes of the fixed scene before writing derived outputs."""
    frames = range(1, 40)
    for i in frames:
        path = folder / f"{i:03d}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
    return frames
