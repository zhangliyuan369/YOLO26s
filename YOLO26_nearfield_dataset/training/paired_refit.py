"""V10. Refine double-center coordinates without feeding the result back into counting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import multiprocessing
from pathlib import Path

import cv2
import numpy as np
from scipy.fft import fft2, ifft2
from threadpoolctl import threadpool_limits
import torch

from fringe_fit import maps, maximum
from fringe_net import load
from joint_fit import fit, remainder
from nearfield_fit import response
from tangent_fit import propose, verify
from tangent_rule import choose, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE/'dense_v10'
WEIGHTS = {871001:HERE/'dense_v7/fringe.npz', **{s:ROOT/f'net{s}.npz' for s in (871002,871003)}}
CUTS = json.loads((HERE/'dense_v9/results/lock.json').read_text())['thresholds']
METHODS = ('v9','repeat','spectrum','fusion','restart')
R = np.fft.fftfreq(288)*288
RAD = np.hypot(R[:,None],R)
BAND = (RAD>50)&(RAD<70)
HIGH = 1-np.exp(-.5*(RAD/9)**2)


def spectral(image):
    """Clip high-amplitude global Fourier modes on a log-intensity canvas."""
    x = np.log(np.maximum(image.astype(np.float32),10))
    z = fft2(cv2.copyMakeBorder(x,16,16,16,16,cv2.BORDER_REFLECT))
    mag = abs(z)
    z *= np.minimum(1.,2.5*mag[BAND].mean()/np.maximum(mag,1e-9))*HIGH
    return np.ascontiguousarray(np.expm1(ifft2(z).real[16:-16,16:-16]))


def update(signal, old, k, initial=None):
    p,_ = fit(signal,old if initial is None else initial,k,steps=12)
    xy = p[:,:2]
    if (not np.isfinite(xy).all() or np.any(xy<0) or np.any(xy>=256)
            or np.linalg.norm(xy[0]-xy[1])<4):
        return old
    return xy


def refine(f, image, single, double):
    _,q,k = double
    old = q[:,:2]
    raw = spectral(image)
    blend = .25*f+.75*raw
    # Restart from the best peak of the blended residual, preserving the V9 count.
    _,one,h = single
    center = one[0,:2]
    score = response(remainder(blend,one[:,:5],h),[h])
    y,x = np.ogrid[:256,:256]
    radius2 = (x+.5-center[0])**2+(y+.5-center[1])**2
    score[(radius2<16)|(radius2>361)] = 0
    seed = maximum(score)
    init = old if seed is None else np.stack([center,seed])
    return dict(repeat=update(f,old,k),spectrum=update(raw,old,k),
                fusion=update(blend,old,k),restart=update(blend,old,k,init))


def predict(net,image):
    f,_ = maps(net,image)
    rows,sites = propose(f)

    def best(n):
        return max((r for r in rows if len(r[1])==n),key=lambda r:r[0],default=None)

    def pack(r):
        return None if r is None else [r[0],r[1][:,:2].tolist()]

    s,d = best(1),best(2)
    pred = dict(single=pack(s),double=pack(d))
    if s and d:
        pred['projected'] = verify(image,f,sites,s,d)['projected']
    pred['chosen'] = len(choose(pred,'projected',CUTS))
    if d:
        # One legal hypothesis: keep old coordinates for the restart if single is absent.
        if s:
            changes = refine(f,image,s,d)
        else:
            old = d[1][:,:2]
            raw = spectral(image)
            changes = dict(repeat=update(f,old,d[2]),spectrum=update(raw,old,d[2]),
                           fusion=update(.25*f+.75*raw,old,d[2]),restart=old)
        pred['updates'] = {name:q.tolist() for name,q in changes.items()}
    return pred


def initialize(seed):
    global NET
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    NET = load(WEIGHTS[seed])


def batch(job):
    data,group = job
    rows = []
    for row in group:
        image = cv2.imread(str(data/row['file']),cv2.IMREAD_GRAYSCALE)
        if hashlib.sha256(image.tobytes()).hexdigest()!=row['pixels']:
            raise ValueError(row['file'])
        rows.append(dict(**row,pred=predict(NET,image)))
    return rows


def run(data,out,seed,workers):
    lock = json.loads((ROOT/'lock.json').read_text())
    for file,digest in lock.items():
        if sha(HERE/file)!=digest:
            raise ValueError(file)
    groups = {}
    with (data/'test.jsonl').open() as f:
        for row in map(json.loads,f):
            groups.setdefault(row['seed'],[]).append(row)
    with threadpool_limits(limits=1), ProcessPoolExecutor(workers,initializer=initialize,
            initargs=(seed,),mp_context=multiprocessing.get_context('fork')) as pool, \
            gzip.open(out/f'{seed}.jsonl.gz','xt') as f:
        for rows in pool.map(batch,[(data,g) for g in groups.values()]):
            for r in rows:
                print(json.dumps(r,separators=(',',':'),allow_nan=False),file=f)
            print(seed,rows[0]['seed'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seeds',nargs='+',type=int,choices=WEIGHTS,default=list(WEIGHTS))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for seed in args.seeds:
        run(args.data,args.out,seed,args.workers)
