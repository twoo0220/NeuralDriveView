'Evaluate Telea and the local conditional VAE on residual holes.'
from neuraldrive.dataset import SCENE, output_root, sequence_frames
from torch import nn
from torch.nn import functional as F
import argparse
import cv2 as cv
import json
import numpy as np
import torch


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1), nn.SiLU())


class InpaintVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(block(7, 24, 2), block(24, 40, 2), block(40, 48))
        self.posterior = nn.Sequential(block(7, 16, 2), block(16, 24, 2), nn.Conv2d(24, 8, 1))
        self.decoder = nn.Sequential(block(52, 48), block(48, 32),
                                     nn.Conv2d(32, 12, 3, padding=1), nn.PixelShuffle(2),
                                     nn.Conv2d(3, 12, 3, padding=1), nn.PixelShuffle(2), nn.Tanh())

    @staticmethod
    def estimate(masked, mask):
        # Estimate local color using only visible pixels at progressively wider scales.
        small = F.avg_pool2d(torch.cat([masked, 1-mask], 1), 4)
        base = 0.
        for size in (21, 13, 7, 3):
            sums = F.avg_pool2d(small, size, 1, size//2)
            weight = sums[:, 3:]
            base = torch.where(weight > .03, sums[:, :3] / weight.clamp_min(.03), base)
        return F.interpolate(base, size=masked.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, masked, mask, target=None):
        cond = torch.cat([masked, mask], 1)
        base = self.estimate(masked, mask)
        features = self.context(torch.cat([cond, base], 1))
        z = torch.randn_like(features[:, :4])
        kl = 0.
        if target is not None:
            mu, logvar = self.posterior(torch.cat([cond, target], 1)).chunk(2, 1)
            logvar = logvar.clamp(-8, 5)
            kl = .5 * (mu.square() + logvar.exp() - logvar - 1).mean() / mask.mean()
            z = mu + (logvar * .5).exp() * z
        pred = self.decoder(torch.cat([features, z], 1))
        return masked + mask * (base + .15 * pred).clamp(0, 1), kl


def output_folder():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true", help="Use python -m neuraldrive.pipeline --cuda outputs")
    args = parser.parse_args()
    return output_root(args.cuda) / "sequence" / SCENE


def eligible(holes):
    # Do not synthesize the interiors of large unseen regions.
    return holes & (cv.distanceTransform(holes.astype(np.uint8),cv.DIST_L2,5) <= 12)


def telea(image, holes, fill):
    # Seed deep voids with their nearest boundary color to avoid dark halos.
    _, labels = cv.distanceTransformWithLabels(holes.astype(np.uint8),cv.DIST_L2,5,
                                               labelType=cv.DIST_LABEL_PIXEL)
    lut = np.zeros((labels.max()+1,3),np.uint8)
    lut[labels[~holes]] = image[~holes]
    guess = cv.inpaint(lut[labels],fill.astype(np.uint8),3,cv.INPAINT_TELEA)
    return np.where(fill[:,:,None],guess,image)


@torch.inference_mode()
def vae(model, image, holes, fill):
    # Fixed latent noise across frames. Keep measured pixels byte-identical.
    torch.manual_seed(17)
    mask = torch.from_numpy(holes).cuda().float()[None,None]
    frame = torch.from_numpy(image).cuda().permute(2,0,1)[None].float()/255
    pred,_ = model(frame*(1-mask),mask)
    guess = (pred[0].permute(1,2,0)*255).round().byte().cpu().numpy()
    return np.where(fill[:,:,None],guess,image)


def main():
    folder = output_folder()
    model = InpaintVAE().cuda().eval()
    model.load_state_dict(torch.load("weights/front_vae.pt",weights_only=True))
    results = []
    for i in sequence_frames(folder):
        with np.load(folder/f"{i:03d}.npz") as record:
            image = record["image"]
            holes = record["depth"] == 0
        fill = eligible(holes)
        # Translate the real mask onto observed pixels to obtain a proxy reference.
        valid = cv.erode((~holes).astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
        probe = np.roll(fill,(-125,91),axis=(0,1)) & valid
        hidden = holes | probe
        test = image.copy()
        test[probe] = 0
        row = dict(frame=i, missing=int(holes.sum()), filled=int(fill.sum()), test=int(probe.sum()))
        for key,fn in [('telea',telea),('vae',lambda *a:vae(model,*a))]:
            restored = fn(test,hidden,probe)
            if probe.any():
                row[key] = float(cv.absdiff(restored,image)[probe].mean())
            actual = fn(image,holes,fill)
            assert np.array_equal(actual[~fill],image[~fill])
            if not cv.imwrite(str(folder/f"{i:03d}-{key}.png"),actual):
                raise OSError(key)
        results.append(row)
    metrics = {k:sum(r.get(k,0)*r['test'] for r in results)/sum(r['test'] for r in results)
               for k in ('telea','vae')}
    selected = min(metrics,key=metrics.get)
    report = dict(mae=metrics,selected=selected,frames=results)
    (folder/'repair.json').write_text(json.dumps(report,indent=2))
    print(metrics,selected,sum(r['test'] for r in results))


if __name__ == '__main__':
    main()
