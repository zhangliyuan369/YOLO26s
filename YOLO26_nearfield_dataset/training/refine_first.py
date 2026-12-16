"""Measure second-source evidence before and after the same coordinate update."""
import argparse
import gzip
import json
import hashlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from fringe_fit import maps
from fringe_net import load
from joint_fit import fit
from paired_refit import WEIGHTS, spectral
from tangent_fit import propose, verify
from tangent_rule import HERE, sha

ROOT = HERE/'dense_v11'


def strength(image):
    log = np.log(np.maximum(image.astype(np.float32),10))
    return float(np.std(log-cv2.GaussianBlur(log,(0,0),3)))


def weight(noise,gap):
    texture = np.clip((noise-.014)/.017,0,1)
    separation = np.clip((gap-6.)/2.,0,1)
    return float(.10+texture*(.30+.35*separation))


def solve(f,b,d,w):
    _,q,k = d
    p,h = fit((1-w)*f+w*b,q[:,:2],k,steps=12)
    xy = p[:,:2]
    if (not np.isfinite(xy).all() or (xy<0).any() or (xy>=256).any()
            or np.linalg.norm(xy[0]-xy[1])<4):
        return d
    return (0.,np.column_stack([p,np.zeros((2,2))]),h)


def evidence(image,net):
    f,_ = maps(net,image)
    rows,sites = propose(f)
    def best(n):
        return max((r for r in rows if len(r[1])==n),key=lambda r:r[0],default=None)
    def pack(r):
        return None if r is None else [r[0],r[1][:,:2].tolist()]
    s,d = best(1),best(2)
    pred = dict(single=pack(s),double=pack(d))
    if d is None:
        return pred
    b = spectral(image)
    gap = np.linalg.norm(d[1][0,:2]-d[1][1,:2])
    level = strength(image)
    alpha = weight(level,gap)
    fixed = solve(f,b,d,.75)
    post = solve(f,b,d,alpha) if alpha!=.75 else fixed
    pred.update(level=level,alpha=alpha,constant=pack(fixed)[1],adaptive=pack(post)[1])
    if s is not None:
        # Scale the clipped contrast to positive intensities for the same log transform.
        clean = 128.*np.maximum(1.+b,.15)
        pred['projected'] = verify(image,f,sites,s,d)['projected']
        pred['late_raw'] = verify(image,f,sites,s,post)['projected']
        for name,hyp in [('early',d),('late',post),('fixed',fixed)]:
            scores = verify(clean,f,sites,s,hyp)
            pred[name] = scores['projected']
            pred[name+'_plane'] = scores['no_filter']
            pred[name+'_cnn'] = scores['restored']
    return pred


def init(seed):
    global NET
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    NET = load(WEIGHTS[seed])


def job(item):
    folder,rows = item
    result = []
    for r in rows:
        a = cv2.imread(str(folder/r['file']),cv2.IMREAD_GRAYSCALE)
        assert hashlib.sha256(a.tobytes()).hexdigest()==r['pixels']
        result.append(dict(**r,pred=evidence(a,NET)))
    return result


def run(folder,out,seed,workers):
    groups = {}
    for r in map(json.loads,(folder/'test.jsonl').read_text().splitlines()):
        groups.setdefault(r['seed'],[]).append(r)
    with threadpool_limits(limits=1), ProcessPoolExecutor(workers,initializer=init,
            initargs=(seed,),mp_context=multiprocessing.get_context('fork')) as pool, gzip.open(out,'xt') as f:
        for rows in pool.map(job,[(folder,g) for g in groups.values()]):
            for row in rows:
                print(json.dumps(row,separators=(',',':'),allow_nan=False),file=f)
            print(seed,rows[0]['seed'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--seeds',type=int,nargs='+',choices=WEIGHTS,default=list(WEIGHTS))
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for net in args.seeds:
        run(args.data,args.output/f'{net}.jsonl.gz',net,args.workers)
