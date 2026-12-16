"""Synchronized single-crop timing and prediction replay. No model load or disk in timers."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import time

import cv2
import numpy as np
import scipy
import torch
from threadpoolctl import threadpool_limits

from disk_predict import validate, configure, localize
from disk_rule import ROOT,choose
from fringe_net import load,contrast
from paired_refit import WEIGHTS
from joint_audit import matched
from tangent_rule import records,sha


def percentile(x):
    return dict(samples=len(x),p50_ms=round(float(np.median(x)),4),
                p95_ms=round(float(np.percentile(x,95)),4))


@torch.inference_mode()
def benchmark(data,device,warmup,reps,groups):
    validate()
    configure(device)
    cuda=device.startswith('cuda')
    net=load(WEIGHTS[871001],device)
    path=ROOT/'results/test_871001.jsonl.gz'
    rows=[r for r in records(path) if r['seed']<931000+groups]
    assert len(rows)==groups*28
    images=[]
    for r in rows:
        a=cv2.imread(str(data/'test'/r['file']),cv2.IMREAD_UNCHANGED)
        if a is None or hashlib.sha256(a.tobytes()).hexdigest()!=r['pixels']:
            raise ValueError(r['file'])
        images.append(a)
    x=[torch.from_numpy(contrast(a))[None,None].to(device) for a in images]

    def timed(fn,arg):
        if cuda:
            torch.cuda.synchronize(device)
        start=time.perf_counter_ns()
        value=fn(arg)
        if cuda:
            torch.cuda.synchronize(device)
        return value,(time.perf_counter_ns()-start)*1e-6

    for i in range(warmup):
        localize(images[i%len(images)],net)
        net(x[i%len(images)])
    times,cnn=[],[]
    counts=Counter()
    hits=[0,0,0]
    same=0
    for rep in range(reps):
        for i in np.random.default_rng(940+rep).permutation(len(rows)):
            _,duration=timed(net,x[i])
            cnn.append(duration)
            (pred,branch),duration=timed(lambda a:localize(a,net),images[i])
            times.append(duration)
            if rep==0:
                counts[branch]+=1
                r=rows[i]
                expected=choose(r['pred'],'after_gain',{})
                match=len(pred)==len(expected) and np.allclose(pred,expected,rtol=0,atol=1e-5)
                same+=int(match)
                hits[len(r['xy'])]+=matched(np.asarray(r['xy']).reshape(-1,2),pred)[0]['exact1']
    if not cuda and same!=len(rows):
        raise ValueError(f'Compact path differs on {len(rows)-same} crops')
    cpu=platform.processor()
    if Path('/proc/cpuinfo').exists():
        cpu=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                  if s.startswith('model name')),cpu)
    return dict(device=device,cpu=cpu,gpu=torch.cuda.get_device_name(device) if cuda else None,
                torch=torch.__version__,cuda=torch.version.cuda,opencv=cv2.__version__,
                numpy=np.__version__,scipy=scipy.__version__,python=platform.python_version(),
                script=sha(Path(__file__)),predict=sha(Path(__file__).with_name('disk_predict.py')),
                archive=sha(path),weights=sha(WEIGHTS[871001]),batch=1,cpu_threads=1,warmup=warmup,
                groups=groups,frames=len(images),reps=reps,exact1_by_count=hits,branch=counts,
                match_archive_atol_1e_minus_5=same,cnn_only=percentile(cnn),image_to_centers=percentile(times))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--device',choices=['cpu','cuda:0'],required=True)
    p.add_argument('--groups',type=int,default=18)
    p.add_argument('--warmup',type=int,default=24)
    p.add_argument('--reps',type=int,default=2)
    a=p.parse_args()
    if a.out.exists() or min(a.groups,a.warmup,a.reps)<1 or a.groups>72:
        p.error('Use a fresh output, positive counts and 1 to 72 groups.')
    with threadpool_limits(limits=1):
        result=benchmark(a.data,a.device,a.warmup,a.reps,a.groups)
    with a.out.open('x') as f:
        print(json.dumps(result,indent=2),file=f)
    print(json.dumps(result,indent=2))
