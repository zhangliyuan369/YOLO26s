"""Freeze Dense-v6 inputs, then infer using only query pixels and optional references."""
import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from nearfield_data import SPLITS
from nearfield_fit import analyze,previous

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(folder,name,expected):
    path = folder/(name+'.png')
    if sha(path)!=expected:
        raise ValueError(path)
    with Image.open(path) as im:
        return np.asarray(im)


def group(job):
    folder,rows = job
    cache,refs = {},{}
    for row in rows:
        key,query,ref = row['key'],row['query'],row['ref']
        img = read(folder,query,row['sha256'])
        if ref not in refs:
            refs[ref] = read(folder,ref,row['ref_sha256'])
        if query not in cache:
            cache[query] = dict(v5=previous(img),single=analyze(img))
        yield dict(key=key,**cache[query],paired=analyze(img,refs[ref]))


def collect(job):
    return list(group(job))


def run(data,out,workers):
    files = ('nearfield_data.py','nearfield_fit.py','nearfield_run.py','joint_stress.py',
             'pair_distance_study.py','joint_fit.py','mixed_fit.py','wide_fit.py')
    stamp = dict(code={k:sha(HERE/k) for k in files},
                 data={k:sha(data/(k+'.jsonl')) for k in SPLITS},
                 numpy=np.__version__,opencv=cv2.__version__)
    out.mkdir(parents=True,exist_ok=False)
    (out/'lock.json').write_text(json.dumps(stamp,indent=2))
    for split,seeds in SPLITS.items():
        rows = list(map(json.loads,(data/(split+'.jsonl')).read_text().splitlines()))
        groups = [[{k:r[k] for k in ('key','query','ref','sha256','ref_sha256')}
                   for r in rows if r['seed']==s] for s in seeds]
        if any(len(batch)!=39 for batch in groups) or len(rows)!=39*len(seeds):
            raise ValueError('Design mismatch')
        if stamp['code']!={k:sha(HERE/k) for k in files} or stamp['data'][split]!=sha(data/(split+'.jsonl')):
            raise ValueError('Frozen input changed')
        with ProcessPoolExecutor(workers) as pool,gzip.open(out/(split+'.jsonl.gz'),'xt') as f:
            for seed,batch in zip(seeds,pool.map(collect,[(data/split,g) for g in groups]),strict=True):
                for pred in batch:
                    f.write(json.dumps(pred,allow_nan=False,separators=(',',':'))+'\n')
                print(split,seed,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=2)
    args = p.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        run(args.data,args.out,args.workers)
