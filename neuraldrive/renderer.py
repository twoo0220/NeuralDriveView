"""Layer filtering, hole repair and temporal reprojection."""
from pathlib import Path
import cv2 as cv
import numpy as np

from neuraldrive.dataset import SCENE
from neuraldrive.geometry import apply, transform, virtual


EYE, TARGET = np.array([-6., 0., 3.5]), np.array([5., 0., 0.])


def merge_history(current,z,mask,layers):
    holes = mask > 0
    # Small color-only repairs use the local rim depth for occlusion.
    repaired = (z==0) & ~holes
    z[repaired] = cv.dilate(z,np.ones((19,19),np.uint8))[repaired]
    for image, depth in layers:
        take = holes & (depth > 0)
        current[take], z[take], holes[take] = image[take], depth[take], False
    return current, z


def write_history(frame, p, rgb, path):
    # Retain road-level candidates and discard the recording vehicle footprint.
    valid = (abs(p[:,2]) < .35) & (np.linalg.norm(p[:,:2],axis=1) < 24)
    valid &= ~((abs(p[:,1])<1.15) & (p[:,0]>-1.3) & (p[:,0]<4))
    np.savez(path, xyz=p[valid], bgr=rgb[valid], token=frame["LIDAR_TOP"]["token"])


def small_holes(depth, max_area=256, max_ratio=1.15):
    holes = (depth == 0).astype(np.uint8)
    _, labels, stats, _ = cv.connectedComponentsWithStats(holes, connectivity=8)
    fill = np.zeros_like(holes)
    height, width = holes.shape
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area > max_area or x == 0 or y == 0 or x+w == width or y+h == height:
            continue
        roi = np.s_[y-1:y+h+1, x-1:x+w+1]
        island = labels[roi] == label
        rim = cv.dilate(island.astype(np.uint8), np.ones((3,3), np.uint8)).astype(bool)
        z = depth[roi][rim & ~island]
        if z.size and z.min() > 0 and z.max() <= max_ratio*z.min():
            fill[roi][island] = 255
    return fill


def repair(image, depth):
    fill = small_holes(depth)
    # Prevent large voids from contributing their background color to the fill.
    repaired = image.copy()
    if fill.any():
        _, labels = cv.distanceTransformWithLabels((depth == 0).astype(np.uint8),
                                                    cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL)
        palette = np.zeros((labels.max()+1, 3), np.uint8)
        palette[labels[depth > 0]] = image[depth > 0]
        interpolated = cv.inpaint(palette[labels], fill, 3, cv.INPAINT_TELEA)
        repaired[fill > 0] = interpolated[fill > 0]
    return repaired, fill


def merge_layers(original, z0, strict, z1):
    # Keep the original sample when the filter uncovers no alternate observation.
    uncertain = (z0 > 0) & (z1 == 0)
    filtered, z = strict.copy(), z1.copy()
    filtered[uncertain], z[uncertain] = original[uncertain], z0[uncertain]
    final, fill = repair(filtered, z)
    missing = ((z == 0) & (fill == 0)).astype(np.uint8)*255
    return final, z, missing


def static_points(xyz, boxes, pose):
    # Rasterize annotated footprints on a local 5 cm grid with a 30 cm margin.
    grid = np.zeros((1201,1201),np.uint8)
    for box in boxes:
        w,l,_ = box["size"]
        corners = np.array([[1,1,0],[1,-1,0],[-1,-1,0],[-1,1,0]])*[l/2+.3,w/2+.3,0]
        ego = apply(np.linalg.solve(pose,transform(box)),corners)
        cv.fillConvexPoly(grid,np.rint(ego[:,:2]*20+600).astype(np.int32),1)
    x,y = np.rint(xyz[:,:2]*20+600).astype(int).T
    valid = (x>=0)&(x<1201)&(y>=0)&(y<1201)
    valid[valid] = grid[y[valid],x[valid]] == 0
    return valid


def history_layers(data, boxes, index, history_dir=None):
    if history_dir is None:
        history_dir = Path("outputs/history") / SCENE
    target = data.frames[index-1]["LIDAR_TOP"]
    pose = data.ego(target)
    for offset in range(1, 6):
        prior = index-offset
        if prior < 1:
            break
        src = data.frames[prior-1]["LIDAR_TOP"]
        dt = (target["timestamp"]-src["timestamp"])/1e6
        with np.load(history_dir/f"{prior:03d}.npz") as cache:
            if str(cache["token"]) != src["token"] or dt <= 0:
                raise ValueError("Cache or timestamp mismatch")
            p,c = cache["xyz"],cache["bgr"]
        source_pose = data.ego(src)
        aligned = apply(np.linalg.solve(pose,source_pose),p)
        near = (abs(aligned[:,2]) < .45) & (np.linalg.norm(aligned[:,:2],axis=1)<15)
        p,c,aligned = p[near],c[near],aligned[near]
        static = static_points(p,boxes[src["sample_token"]],source_pose)
        static &= static_points(aligned,boxes[target["sample_token"]],pose)
        yield virtual(aligned[static], c[static], EYE, TARGET)
