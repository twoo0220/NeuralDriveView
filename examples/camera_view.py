'Interactive orthographic view of nuScenes camera calibration in ego coordinates.'
from pathlib import Path
import argparse
import cv2 as cv
import numpy as np

from neuraldrive.dataset import CHANNELS, load_scene
from neuraldrive.geometry import rotation


COLORS = [(202, 239, 76), (94, 204, 255), (255, 176, 92),
          (172, 126, 255), (255, 143, 197), (118, 240, 170)]


WHITE = (243, 239, 223)


MUTED = (172, 153, 134)


DEPTH = 3.0


def geometry(root, scene):
    streams, cal = load_scene(root, scene)
    cameras = []
    for name in CHANNELS:
        row = streams[name][0]
        par = cal[row["calibrated_sensor_token"]]
        r = rotation(par["rotation"])
        center = np.array(par["translation"])
        w, h = row["width"], row["height"]
        pixels = np.array([[0, 0, 1], [w-1, 0, 1], [w-1, h-1, 1], [0, h-1, 1]])
        rays = np.linalg.solve(par["camera_intrinsic"], pixels.T)
        corners = center + DEPTH * (r @ rays).T
        cameras.append((center, r[:, 2], corners))
    return cameras


class Viewer:
    def __init__(self, cameras, scene):
        self.cameras = cameras
        self.scene = scene
        self.reset()

    def reset(self):
        self.yaw, self.pitch, self.zoom = 215., 36., 1.
        self.selected = 0
        self.drag = None
        self.dirty = True

    def mouse(self, event, x, y, flags, _):
        if event == cv.EVENT_LBUTTONDOWN and x < 900:
            self.drag = (x, y)
        elif event == cv.EVENT_LBUTTONUP:
            self.drag = None
        elif event == cv.EVENT_MOUSEMOVE and self.drag and flags & cv.EVENT_FLAG_LBUTTON:
            self.yaw -= (x - self.drag[0]) * .4
            self.pitch = np.clip(self.pitch + (y - self.drag[1]) * .35, 2, 90)
            self.drag = (x, y)
        elif event == cv.EVENT_MOUSEWHEEL:
            self.zoom = np.clip(self.zoom * (1.12 if flags > 0 else 1/1.12), .35, 5)
        else:
            return
        self.dirty = True

    def draw(self):
        image = np.full((760, 1240, 3), (26, 19, 14), np.uint8)
        view = image[:, :900]
        a, b = np.radians([self.yaw, self.pitch])
        right = np.array([-np.sin(a), np.cos(a), 0])
        eye = np.array([np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), np.sin(b)])
        basis = np.array([right, np.cross(right, eye)])

        def xy(p):
            return tuple(np.rint([450, 390] + 65*self.zoom*(basis @ (np.asarray(p)-[.65, 0, 1]))).astype(int))

        def line(p, q, color, width=1):
            cv.line(view, xy(p), xy(q), color, width, cv.LINE_AA)

        def text(s, pos, color=WHITE, size=.51, target=image):
            cv.putText(target, s, pos, cv.FONT_HERSHEY_SIMPLEX, size, color, 1, cv.LINE_AA)

        for i in range(-10, 11):
            color = (68, 51, 37) if i == 0 else (43, 33, 25)
            line([i,-10,0], [i,10,0], color)
            line([-10,i,0], [10,i,0], color)
        for axis, name, color in zip(np.eye(3), ("+X", "+Y", "+Z"),
                                      [(92,102,255), (124,224,120), (255,158,89)]):
            cv.arrowedLine(view, xy([0,0,0]), xy(axis*2.5), color, 2, cv.LINE_AA)
            text(name, xy(axis*2.8), color, target=view)
        cv.circle(view, xy([0,0,0]), 4, WHITE, -1, cv.LINE_AA)
        for i, (center, axis, corners) in enumerate(self.cameras):
            if self.selected not in (0, i+1):
                continue
            color = COLORS[i]
            dim = tuple(int(v*.62) for v in color)
            for p, q in zip(corners, np.roll(corners, -1, axis=0)):
                line(center, p, dim)
                line(p, q, color)
            cv.arrowedLine(view, xy(center), xy(center+axis*DEPTH), color, 2, cv.LINE_AA, tipLength=.08)
            cv.circle(view, xy(center), 5, color, -1, cv.LINE_AA)
            x, y = xy(center+axis*DEPTH)
            cv.circle(view, (x,y), 11, color, -1, cv.LINE_AA)
            text(str(i+1), (x-5,y+5), (20,18,14), .45, view)

        image[:,900:] = (37,28,22)
        image[:67,:900] = (26,19,14)
        text("NeuralDriveView   /   CAMERA RIG", (24,39), WHITE, .7)
        text(self.scene + "    |    GRID  1 m", (638,38), MUTED)
        text("CAMERA   /   EGO FRAME", (924,39), WHITE, .62)
        text("Position (m)    /    Optical yaw", (924,72), MUTED)
        for i, (pos, axis, _) in enumerate(self.cameras):
            y = 115 + i*78
            c = COLORS[i] if self.selected in (0,i+1) else MUTED
            text(f"{i+1}   {CHANNELS[i][4:].replace('_',' ')}", (924,y), c, .56)
            degrees = np.degrees(np.arctan2(axis[1], axis[0]))
            text("  ".join(f"{v:+.2f}" for v in pos) + f"    {degrees:+.1f} deg", (924,y+26), WHITE, .46)
        for i, s in enumerate(["X forward    Y left    Z up", "Frustum depth   3 m", "Drag   Orbit     Wheel   Zoom",
                               "1-6   Isolate     0   All", "T   Top     R   Reset     Q   Exit"]):
            text(s, (924,600+i*31), MUTED if i<2 else WHITE)
        self.dirty = False
        return image


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("data/nuscenes"))
    ap.add_argument("--scene", default="scene-0061")
    ap.add_argument("--save", type=Path, help="Save a still image and exit")
    args = ap.parse_args()
    viewer = Viewer(geometry(args.root, args.scene), args.scene)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        if not cv.imwrite(str(args.save), viewer.draw()):
            raise SystemExit("Cannot save image")
        return
    window = "NeuralDriveView | Camera rig"
    cv.namedWindow(window, cv.WINDOW_AUTOSIZE)
    cv.setMouseCallback(window, viewer.mouse)
    try:
        while True:
            if viewer.dirty:
                cv.imshow(window, viewer.draw())
            key = cv.waitKey(16) & 255
            if key in (27, ord("q")) or cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                viewer.reset()
            elif key == ord("t"):
                viewer.yaw, viewer.pitch = 180., 90.
            elif ord("0") <= key <= ord("6"):
                viewer.selected = key - ord("0")
            else:
                continue
            viewer.dirty = True
    finally:
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
