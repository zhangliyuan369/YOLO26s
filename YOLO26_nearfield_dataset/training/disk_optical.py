"""Post hoc full-pipeline control replacing learned restoration by spectral clipping."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

import cv2
from threadpoolctl import threadpool_limits

from disk_predict import validate,localize
from disk_rule import ROOT
from tangent_rule import records


def infer(item):
    data,r=item
    a=cv2.imread(str(data/r['file']),cv2.IMREAD_GRAYSCALE)
    assert hashlib.sha256(a.tobytes()).hexdigest()==r['pixels']
    xy,branch=localize(a,None)
    return dict(file=r['file'],pixels=r['pixels'],xy=xy,branch=branch)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=5)
    args=p.parse_args()
    validate()
    cv2.setNumThreads(1)
    rows=records(ROOT/'results/test_871001.jsonl.gz')
    with threadpool_limits(limits=1), ProcessPoolExecutor(args.workers) as pool, gzip.open(args.out,'xt') as f:
        for r in pool.map(infer,[(args.data/'test',dict(file=r['file'],pixels=r['pixels'])) for r in rows],chunksize=10):
            print(json.dumps(r,separators=(',',':')),file=f)
