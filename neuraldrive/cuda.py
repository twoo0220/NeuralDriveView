'CUDA back-projection and nearest-depth splatting for the fixed 960x540 canvas.'
from torch.nn import functional as F
import cv2 as cv
import numpy as np
import torch

from neuraldrive.dataset import CHANNELS
from neuraldrive.geometry import viewpoint


@torch.inference_mode()
def cloud(data, frame, maps, images, stride=3):
    z = torch.from_numpy(np.stack([maps[n] for n in CHANNELS])).cuda()
    if not torch.isfinite(z).all() or z.min() <= 0:
        raise ValueError("Invalid depth map")
    lo = -F.max_pool2d(-z, 9, stride, 4)
    hi = F.max_pool2d(z, 9, stride, 4)
    z = z[:,::stride,::stride]
    keep = ~((hi > lo*1.25) & (torch.minimum(z-lo,hi-z) > .15*(hi-lo)))
    y,x = torch.meshgrid(torch.arange(z.shape[1],device='cuda')*stride,
                         torch.arange(z.shape[2],device='cuda')*stride,indexing='ij')
    uv = torch.stack([x,y,torch.ones_like(x)],-1).reshape(-1,3).double()
    transforms, ks = zip(*(data.camera(frame['LIDAR_TOP'], frame[n]) for n in CHANNELS))
    inv = torch.from_numpy(np.linalg.inv(np.stack(ks))).cuda()
    pose = torch.from_numpy(np.linalg.inv(np.stack(transforms))).cuda()
    rays = uv @ inv.transpose(1,2)
    xyz = rays*z.reshape(len(CHANNELS),-1,1)
    points = xyz @ pose[:,:3,:3].transpose(1,2) + pose[:,None,:3,3]
    bgr = np.stack([images[n][::stride,::stride] for n in CHANNELS])
    return points.reshape(-1,3).float(), torch.from_numpy(bgr.reshape(-1,3)).cuda(), keep.flatten()


@torch.inference_mode()
def raster(points, colors, eye, target, keep=None, radius=2):
    basis,k = viewpoint(eye,target)
    h,w = 540,960
    p = (points.double()-torch.as_tensor(eye,device='cuda')) @ torch.as_tensor(basis.T,device='cuda')
    z = p[:,2].contiguous()
    xy = torch.round((p[:,:2]*k[0,0]+z[:,None]*torch.as_tensor(k[:2,2],device='cuda'))/z[:,None]).long()
    x,y = xy.T
    valid = (z>.1)&(x>=0)&(x<w)&(y>=0)&(y<h)
    dst = torch.where(valid,y*w+x,h*w)
    # Positive IEEE depth bits sort monotonically. Low 32 bits identify the winner.
    order = (z.float().view(torch.int32).long()<<32) | torch.arange(len(z),device='cuda')
    sentinel = torch.iinfo(torch.int64).max
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2)
    palette = torch.cat((colors,colors.new_tensor([[24,17,12]])))
    depths = torch.cat((z,z.new_zeros(1)))

    def render(ranks):
        buf = torch.full((h*w+1,),sentinel,device='cuda',dtype=torch.long)
        buf.scatter_reduce_(0,dst,ranks,reduce="amin")
        pad = buf.new_full((h+2*radius,w+2*radius),sentinel)
        pad[radius:radius+h,radius:radius+w] = buf[:-1].view(h,w)
        winner = buf[:-1].view(h,w).clone()
        for dy,dx in zip(*np.nonzero(kernel)):
            if dy!=radius or dx!=radius:
                torch.minimum(winner,pad[dy:dy+h,dx:dx+w],out=winner)
        idx = torch.where(winner==sentinel,len(z),winner & 0xffffffff)
        return palette[idx].cpu().numpy(),depths[idx].cpu().numpy()

    full = render(order)
    if keep is None:
        return full
    return full,render(torch.where(keep,order,sentinel))
