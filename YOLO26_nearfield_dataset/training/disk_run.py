"""V12 frozen inference. Record heatmap, analytic and learned candidates on the same inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import multiprocessing
from pathlib import Path

import cv2
from threadpoolctl import threadpool_limits
import torch

from disk_camera import SPLITS
from fringe_fit import maps, maxima, remove_lines, compete
from fringe_net import load
from paired_refit import WEIGHTS
from refine_first import evidence
from tangent_rule import HERE,sha

ROOT=HERE/'dense_v12'


def init(seed):
    global NET,PRIMARY
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    NET=load(WEIGHTS[seed])
    PRIMARY=seed==871001


def batch(job):
    folder,rows=job
    result=[]
    for r in rows:
        a=cv2.imread(str(folder/r['file']),cv2.IMREAD_GRAYSCALE)
        assert hashlib.sha256(a.tobytes()).hexdigest()==r['pixels']
        pred=evidence(a,NET)
        # Retain every quantity used by the locked v11 rescue rules.
        for k in list(pred):
            if k.endswith(('_cnn','_plane')) or k in ('fixed','level','alpha'):
                del pred[k]
        if PRIMARY:
            f,h=maps(NET,a)
            pred.update(heat=maxima(h),optics=compete(remove_lines(a)),restored=compete(f))
        result.append(dict(**r,pred=pred))
    return result


def run(data,folder,split,seed,workers):
    groups={}
    for r in map(json.loads,(data/split/'test.jsonl').read_text().splitlines()):
        groups.setdefault(r['seed'],[]).append(r)
    assert list(groups)==list(SPLITS[split])
    folder.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1), ProcessPoolExecutor(workers,initializer=init,
            initargs=(seed,),mp_context=multiprocessing.get_context('fork')) as pool, \
            gzip.open(folder/f'{split}_{seed}.jsonl.gz','xt') as f:
        for rows in pool.map(batch,[(data/split,g) for g in groups.values()]):
            for r in rows:
                print(json.dumps(r,separators=(',',':'),allow_nan=False),file=f)
            print(seed,rows[0]['seed'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=SPLITS)
    p.add_argument('data',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--workers',type=int,default=5)
    args=p.parse_args()
    if args.split=='test':
        spec=json.loads((args.folder/'lock.json').read_text())
        for name,digest in spec['code'].items():
            if sha(HERE/name)!=digest:
                raise ValueError(name)
    for seed in ([871001] if args.split=='cal' else WEIGHTS):
        run(args.data,args.folder,args.split,seed,args.workers)
