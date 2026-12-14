"""New test-only groups for the second-ring verification experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from fringe_data import stress
from nearfield_data import scenes, textures
from pair_distance_study import camera
from similarity_run import disk, intensity

SPLITS = {'standard':range(891000,891064), 'stress':range(892000,892048), 'direct':range(893000,893048)}


def direct(seed):
    """New phase/strength draws, separable quadrature and an independent camera model."""
    rng = np.random.default_rng(seed)
    mid = rng.uniform(51,205,2)
    theta = rng.uniform(0,2*np.pi)
    direction = np.array([np.cos(theta), np.sin(theta)])
    # At both k levels 2*1.30*r < 6, so compact source supports do not intersect.
    k = rng.uniform(.022,.028)
    ratio = (.30,.45,.65)[seed%3]
    angle = (-60,0,60)[(seed//3)%3]
    detector = (np.arange(512)+.5)/2
    def response(xy):
        return disk(detector-xy[0],detector-xy[1],k)
    def integrate(im):
        return im.reshape(256,2,256,2).mean((1,3))
    center = response(mid)
    yield 'empty',0,'none',[],np.ones((256,256))
    yield 'C',0,'interior',[mid.tolist()],integrate(abs(1-.54*center)**2)
    yield 'W',0,'interior',[mid.tolist()],integrate(abs(1-.54*ratio*np.exp(1j*np.deg2rad(angle))*center)**2)
    for gap in (6,8,10,12):
        xy = mid + np.array([[-.5],[.5]])*gap*direction
        signal = intensity([response(pos) for pos in xy],ratio,angle)
        yield 'CW',gap,'interior',xy.tolist(),integrate(signal)


def direct_camera(seed):
    rng = np.random.default_rng([seed,908])
    y,x = np.mgrid[:256,:256]
    bg = 1+.045*np.sin(x*.027+y*.018)
    for _ in range(3):
        a,b = rng.uniform(-.59,.59,2)
        bg += rng.uniform(.012,.030)*np.cos(a*x+b*y+rng.uniform(-.001,.001)*x*y+rng.uniform(0,6.28))
    bg *= np.exp(rng.normal(0,.004,(256,256)))
    def capture(signal):
        charge = rng.poisson(17000*bg*signal)+rng.normal(0,14,(256,256))
        return np.rint(np.clip(charge/17000*141,0,255)).astype(np.uint8)
    return capture


def generate(job):
    folder,split,seed = job
    if split=='direct':
        capture = direct_camera(seed)
        generator = direct
    else:
        fields,noise,_ = textures(seed)
        bg = fields['fixed'][0]
        generator = scenes
        if split=='stress':
            generator = stress
            rng = np.random.default_rng([seed,77])
            a,b = rng.uniform(-.23,.23,2)
            y,x = np.mgrid[:256,:256]
            bg *= 1+.035*np.cos(.51*x+a*y+.0013*y*y)+.025*np.sin(.66*y+b*x-.001*x*x)
            noise *= 1.45
        def capture(signal):
            if split=='stress':
                signal = cv2.GaussianBlur(signal,(0,0),.70)
            return camera(signal,bg,noise)
    rows = []
    for i,(state,gap,region,xy,signal) in enumerate(generator(seed)):
        a = capture(signal)
        path = folder/f'{seed}_{i:02d}.png'
        Image.fromarray(a).save(path,compress_level=3)
        r = dict(seed=seed,file=path.name,region=region,gap=gap,state=state,xy=xy,
                 pixels=hashlib.sha256(a.tobytes()).hexdigest())
        if split=='direct':
            r.update(ratio=(.30,.45,.65)[seed%3],angle=(-60,0,60)[(seed//3)%3])
        rows.append(r)
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--workers',type=int,default=4)
    args = p.parse_args()
    args.folder.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1), ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('fork')) as ex:
        for split,seeds in SPLITS.items():
            with (args.folder/(split+'.jsonl')).open('x') as f:
                for rows in ex.map(generate,[(args.folder,split,s) for s in seeds]):
                    for r in rows:
                        print(json.dumps(r,separators=(',',':')),file=f)
            print(split,len(seeds),flush=True)
