'Export keyframe-faithful and motion-interpolated silent comparison clips.'
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import cv2 as cv
import imageio_ffmpeg as ffmpeg
import json
import numpy as np

from neuraldrive.dataset import sequence_frames
from neuraldrive.reconstruction import eligible, output_folder
from neuraldrive.renderer import EYE, TARGET
from neuraldrive.vehicle import composite, render_car


FPS = 24


Y, X = np.mgrid[:540,:960].astype(np.float32)


GRID = np.stack((X,Y),axis=2)


@contextmanager
def writer(folder, name, width=960, height=540):
    stream = ffmpeg.write_frames(str(folder/name),(width,height),fps=FPS,
                                 pix_fmt_in='bgr24',codec='libx264',macro_block_size=1,
                                 output_params=['-crf','17','-preset','veryfast','-movflags','+faststart'],
                                 quality=None)
    stream.send(None)
    try:
        yield stream
    finally:
        stream.close()


def read(folder, i, method, car):
    with np.load(folder/f'{i:03d}.npz') as record:
        base, z = record['image'], record['depth']
    img = cv.imread(str(folder/f'{i:03d}-{method}.png'))
    if img is None or not np.array_equal(base[z>0],img[z>0]):
        raise ValueError(f'Invalid repaired frame {i}')
    valid = (z>0) | eligible(z==0)
    result, visible = composite(img,z,car)
    paint, _, shadow, plane = car
    alpha = cv.resize(visible.astype(np.float32),(960,540),interpolation=cv.INTER_AREA)
    foreground = cv.resize(np.where(visible[:,:,None],paint,0),(960,540),interpolation=cv.INTER_AREA)
    ground = (z>0) & (np.abs(z-plane)<.55)
    transmission = ((1-alpha)*(1-shadow*ground)).astype(np.float32)
    # Outside this rectangle the vehicle composite is the identity.
    x,y,w,h = cv.boundingRect((transmission != 1).astype(np.uint8))
    roi = np.s_[y:y+h,x:x+w]
    return img, valid.astype(np.uint8), result, foreground, transmission, roi, base


def interpolate(a,b,ab,ba,t):
    # Bidirectional flow is for playback only. Do not feed it back into geometry.
    imgs, valid = [], []
    for frame,flow,amount in ((a,ab,t),(b,ba,1-t)):
        coords = GRID-flow*amount
        imgs.append(cv.remap(frame[0],coords,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE))
        valid.append(cv.remap(frame[1],coords,None,cv.INTER_NEAREST))
    blend = cv.addWeighted(imgs[0],1-t,imgs[1],t,0)
    for j in (0,1):
        cv.copyTo(imgs[j],cv.subtract(valid[j],valid[1-j]),blend)
    # Keep the vehicle and contact shadow fixed in camera space.
    near = a if t<.5 else b
    roi = near[5]
    blend[roi] = np.clip(blend[roi]*near[4][roi][...,None]+near[3][roi],0,255).astype(np.uint8)
    return blend


def main():
    folder = output_folder()
    report = json.loads((folder/'repair.json').read_text())
    method = report['selected']
    car = render_car(EYE,TARGET)
    times = []
    for i in sequence_frames(folder):
        with np.load(folder/f'{i:03d}.npz') as record:
            times.append(int(record['timestamp']))
    times = (np.array(times)-times[0])/1e6
    assert np.all(np.diff(times)>0)
    ends = np.r_[times[1:],times[-1]+np.median(np.diff(times))]
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    a = read(folder, 1,method,car)
    count = 0
    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=3))
        native = stack.enter_context(writer(folder, 'keyframes.mp4'))
        smooth = stack.enter_context(writer(folder, 'drive.mp4'))
        comparison = stack.enter_context(writer(folder, 'repair-comparison.mp4',1280,792))
        for i,end in enumerate(ends):
            b = read(folder, i+2,method,car) if i+1<len(times) else a
            if a is not b:
                gray = [cv.cvtColor(f[0],cv.COLOR_BGR2GRAY) for f in (a,b)]
                ab = flow.calc(gray[0],gray[1],None)
                ba = flow.calc(gray[1],gray[0],None)
            tiles = []
            def variant(key):
                return a[0] if method==key else cv.imread(str(folder/f'{i+1:03d}-{key}.png'))
            for label,img in [('Before',a[6]),('Telea',variant("telea")),
                              ('VAE',variant("vae")),
                              ('Ego + '+method,a[2])]:
                tile = cv.copyMakeBorder(cv.resize(img,(640,360),interpolation=cv.INTER_AREA),
                                         36,0,0,0,cv.BORDER_CONSTANT,value=(34,25,18))
                cv.putText(tile,f'{label}     /     {i+1:02d}     {times[i]:.2f} s',(12,24),0,.57,(224,236,236),1,cv.LINE_AA)
                tiles.append(tile)
            panel = np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])])
            if i==19:
                cv.imwrite(str(folder/'preview.png'),panel)
            def render(frame):
                if frame==start or b is a:
                    return a[2]
                t = (frame/FPS-times[i])/(end-times[i])
                return interpolate(a,b,ab,ba,t)
            start = count
            for result in pool.map(render,range(start,int(np.ceil(end*FPS)))):
                native.send(a[2])
                smooth.send(result)
                comparison.send(panel)
                count += 1
            a = b
    print(method, count, count/FPS)


if __name__=='__main__':
    main()
