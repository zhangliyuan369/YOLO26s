"""Compute candidate-level evidence without labels. CPU workers process whole geometries."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import multiprocessing
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits
import torch

from fringe_net import load
from tangent_fit import infer

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE/'dense_v7/fringe.npz'


def initialize():
    global NET
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    NET = load(WEIGHTS)


def batch(job):
    data, rows = job
    out = []
    for r in rows:
        with Image.open(data/r['file']) as im:
            a = np.asarray(im)
        if hashlib.sha256(a.tobytes()).hexdigest()!=r['pixels']:
            raise ValueError(r['file'])
        out.append(dict(**r,pred=infer(NET,a)))
    return out


def run(data,split,path,workers):
    groups = {}
    with (data/(split+'.jsonl')).open() as f:
        for r in map(json.loads,f):
            groups.setdefault(r['seed'],[]).append(r)
    jobs = [(data,group) for group in groups.values()]
    with threadpool_limits(limits=1), ProcessPoolExecutor(workers,initializer=initialize,
            mp_context=multiprocessing.get_context('fork')) as ex, gzip.open(path,'xt') as f:
        for i,rows in enumerate(ex.map(batch,jobs)):
            for r in rows:
                print(json.dumps(r,allow_nan=False,separators=(',',':')),file=f)
            print(split,i+1,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('split')
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=4)
    args = p.parse_args()
    run(args.data,args.split,args.out,args.workers)
