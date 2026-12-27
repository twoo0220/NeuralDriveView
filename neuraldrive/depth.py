"""DA3 inference and calibration against projected LiDAR."""
from pathlib import Path
import cv2 as cv
import numpy as np
import torch

from neuraldrive.dataset import CHANNELS
from neuraldrive.geometry import lidar_samples


def inputs(model, images):
    rgb = [cv.cvtColor(images[key], cv.COLOR_BGR2RGB) for key in CHANNELS]
    tensor = model.input_processor(rgb, None, None, 504, "upper_bound_resize")[0]
    return tensor[:, None].contiguous()


def raw_heads(net, x):
    features, _ = net.backbone(x, cam_token=None, export_feat_layers=[], ref_view_strategy="saddle_balanced")
    with torch.autocast("cuda", enabled=False):
        out = net._process_depth_head(features, *x.shape[-2:])
    return out.depth, out.sky


def separate_sky(net, depth, sky):
    from addict import Dict
    # DA3 computes a quantile over all supplied pixels. Keep it per camera.
    return torch.cat([net._process_mono_sky_estimation(Dict(depth=d,sky=s)).depth
                      for d,s in zip(depth.split(1),sky.split(1))])


@torch.inference_mode()
def predict(model, x, batch, dtype):
    with torch.autocast("cuda", dtype=dtype):
        heads = [raw_heads(model.model,chunk) for chunk in x.split(batch)]
    depth,sky = (torch.cat(tensors) for tensors in zip(*heads))
    return separate_sky(model.model,depth,sky).reshape(len(x), *x.shape[-2:]).float()


def calibrate(data, frame, images, raw):
    maps, results = {}, []
    for name, depth in zip(CHANNELS, raw):
        row = frame[name]
        k = np.asarray(data.calibration(row)["camera_intrinsic"])
        meters = to_meters(depth,k,images[name].shape)
        m = score(data, frame, name, meters)
        maps[name] = meters * m["metric_calibrated"]["scale"]
        results.append(m)
    return maps, results


MODEL = Path("weights/da3metric-large")


FRAMES = (10, 20, 30)


def to_meters(raw, k, shape):
    # upper_bound_resize rescales each dimension to a multiple of 14.
    h, w = shape[:2]
    rh, rw = raw.shape
    focal = (k[0, 0]*rw/w + k[1, 1]*rh/h) / 2
    return cv.resize(raw.astype(np.float32), (w, h)) * (focal / 300.0)


def score(data, frame, channel, depth):
    ref, pred, test = lidar_samples(data, frame, depth, channel)
    if not np.isfinite(pred).all() or (pred <= 0).any():
        raise ValueError(f"Invalid LiDAR-aligned depth: {channel}")
    scale = float(np.median(ref[~test]/pred[~test]))
    scores = {}
    for key, factor in (("metric", 1.), ("metric_calibrated", scale)):
        errors = abs(pred[test]*factor - ref[test])
        scores[key] = dict(count=int(test.sum()), scale=factor, mae_m=float(errors.mean()),
                           abs_rel=float((errors/ref[test]).mean()))
    return scores


@torch.inference_mode()
def infer_metric_maps(data, model, index, images=None, *, sky_masks=None):
    """Monocular DA3Metric-Large maps in metres, before any LiDAR correction."""
    frame = data.frames[index-1]
    maps = {}
    for name in CHANNELS:
        row = frame[name]
        bgr = images[name] if images is not None else cv.imread(str(data.root/row["filename"]))
        if bgr is None:
            raise ValueError(f"Missing image for {name}")
        rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
        prediction = model.inference(image=[rgb], process_res=504)
        raw = prediction.depth[0]
        if sky_masks is not None and prediction.sky is not None:
            mask = prediction.sky[0].astype(np.uint8)
            sky_masks[name] = cv.resize(mask, rgb.shape[1::-1], interpolation=cv.INTER_NEAREST).astype(bool)
        maps[name] = to_meters(raw, np.array(data.calibration(row)["camera_intrinsic"]), rgb.shape)
    return maps


def infer_maps(data, model, index, images=None):
    """Legacy LiDAR-calibrated maps for the history and benchmark paths."""
    maps = infer_metric_maps(data, model, index, images)
    frame = data.frames[index-1]
    return {name: meters * score(data, frame, name, meters)["metric_calibrated"]["scale"]
            for name, meters in maps.items()}
