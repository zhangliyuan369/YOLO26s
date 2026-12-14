"""Dense-v8 frozen inference and paired synthetic images. No fitting to test labels."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from threadpoolctl import threadpool_limits

from fringe_fit import compete, maps, remove_lines
from fringe_net import load
from fringe_run import HERE, RELEASE, digest
from nearfield_data import scenes, textures
from pair_distance_study import camera

A = range(881000, 881024)
B = range(882000, 882016)
LOW = .017
HIGH = .0265625


def disk(dx, dy, k, n=48):
    """Complex response of one unit soft disk. Midpoint quadrature on normalized source axes."""
    r = 2.6*np.sqrt(LOW/k)
    t = ((np.arange(n)+.5)/n-.5)*2.6
    rho = np.hypot(t[:,None], t)
    mask = .5*(1-np.tanh((rho-1)/.1))
    mask[rho>1.30] = 0.
    def kernel(delta):
        return np.exp(1j*k*(delta[:,None]-r*t)**2)
    return k/(1j*np.pi)*(2.6*r/n)**2*(kernel(dy) @ mask @ kernel(dx).T)


def fields(axis, mid, direction, d, k, n=48):
    xy = mid + np.array([[-.5],[.5]])*direction*d
    assert d > 2*1.30*2.6*np.sqrt(LOW/k)
    return xy, [disk(axis-x,axis-y,k,n) for x,y in xy]


def intensity(parts, ratio, angle):
    first, second = parts
    return abs(1-.54*(first + ratio*np.exp(1j*np.deg2rad(angle))*second))**2


def geometry(seed):
    rng = np.random.default_rng(seed)
    mid = rng.uniform(60,196,2)
    a = rng.uniform(0,2*np.pi)
    return mid, np.array([np.cos(a),np.sin(a)])


def factor(seed):
    mid, direction = geometry(seed)
    axis = (np.arange(512)+.5)/2
    for d in (8,10):
        for k in (LOW,HIGH):
            xy, parts = fields(axis,mid,direction,d,k)
            for ratio in (.45,1.):
                for angle in (-60,0,60):
                    im = intensity(parts,ratio,angle).reshape(256,2,256,2).mean((1,3))
                    meta = dict(seed=seed,gap=d,region='interior',state='pair',xy=xy.tolist(),
                                k=k,ratio=ratio,angle=angle)
                    yield meta, im


def repeat(seed):
    for state,d,area,xy,signal in scenes(seed):
        yield dict(seed=seed,gap=d,region=area,state=state,xy=xy),signal


def evidence(net, image):
    f, _ = maps(net,image)
    return {'joint':compete(f), 'notch':compete(remove_lines(image))}


def run(out, images):
    out.mkdir(exist_ok=False,parents=True)
    images.mkdir(exist_ok=False,parents=True)
    base = json.loads((RELEASE/'results/lock.json').read_text())
    for name, sha in base['code'].items():
        if digest(HERE/name) != sha:
            raise ValueError(name)
    if digest(RELEASE/'fringe.npz') != base['weights']:
        raise ValueError('Unexpected weights')
    net = load(RELEASE/'fringe.npz')
    paths = ['dense_v7/results/lock.json','dense_v7/fringe.npz',
             'dense_v8/protocol.md','similarity_run.py','dense_v7/results/dev.jsonl.gz']
    lock = dict(code={k:digest(HERE/k) for k in paths}, costs={m:base['costs'][m] for m in ('joint','notch')},
                numpy=np.__version__,cv2=cv2.__version__,torch=torch.__version__)
    (out/'lock.json').write_text(json.dumps(lock,indent=2))
    for split,seeds,fn in [('repeat',A,repeat),('factor',B,factor)]:
        with gzip.open(out/(split+'.jsonl.gz'),'xt') as pred, (images/(split+'.jsonl')).open('x') as truth:
            for seed in seeds:
                background,noise,_ = textures(seed)
                for j,(r,signal) in enumerate(fn(seed)):
                    a = camera(signal,background['fixed'][0],noise)
                    path = images/f'{seed}_{j:02d}.png'
                    Image.fromarray(a).save(path,compress_level=3)
                    r.update(file=path.name,pixels=hashlib.sha256(a.tobytes()).hexdigest())
                    print(json.dumps(r,separators=(',',':')),file=truth)
                    print(json.dumps(dict(**r,e=evidence(net,a)),allow_nan=False,separators=(',',':')),file=pred)
                print(split,seed,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('images',type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        run(args.out,args.images)
