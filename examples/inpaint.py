'Standalone conditional VAE for synthetic rectangular holes in nuScenes images.'
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import cv2 as cv
import numpy as np
import torch

from neuraldrive.dataset import load_camera_streams
from neuraldrive.reconstruction import InpaintVAE


TRAIN = ["scene-0103", "scene-0553", "scene-0655", "scene-0757", "scene-0796",
         "scene-0916", "scene-1077", "scene-1094", "scene-1100"]


SIZE = (320, 180)


def images(root, scenes, stride):
    paths = []
    for scene in scenes:
        streams, _, _ = load_camera_streams(root, scene, ("CAM_FRONT",))
        paths.extend(root / r["filename"] for r in streams["CAM_FRONT"][::stride])

    def read(path):
        image = cv.imread(str(path), cv.IMREAD_REDUCED_COLOR_4)
        if image is None:
            raise ValueError(path)
        return cv.resize(image, SIZE, interpolation=cv.INTER_AREA)

    with ThreadPoolExecutor(6) as pool:
        batch = np.stack(list(pool.map(read, paths)))
    return torch.from_numpy(batch).cuda().permute(0, 3, 1, 2).float() / 255


def train(model, data, steps):
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    x = torch.arange(320, device="cuda")[None, None, None, :]
    y = torch.arange(180, device="cuda")[None, None, :, None]
    for step in range(steps):
        real = data[torch.randint(len(data), (12,), device="cuda")]
        a, b, w, h = torch.rand(4, 12, 1, 1, 1, device="cuda").unbind()
        mask = (((x - (30+260*a)).abs() < 10+30*w) &
                ((y - (20+140*b)).abs() < 8+20*h)).float()
        pred, kl = model(real*(1-mask), mask, real)
        loss = (pred-real).abs().sum() / (mask.sum()*3) + .1*kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step+1) % 200 == 0 or step == steps-1:
            print(step+1, 'loss', loss.item(), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("data/nuscenes"))
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--train", action="store_true", required=True, help="Train and save front_vae.pt")
    args = ap.parse_args()
    torch.manual_seed(42)
    model = InpaintVAE().cuda()
    path = Path("weights/front_vae.pt")
    data = images(args.root, TRAIN, 3)
    print("train frames", len(data), flush=True)
    train(model, data, args.steps)
    path.parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), path)


if __name__ == "__main__":
    main()
