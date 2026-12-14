"""Additional control motivated by development images. Translation estimated only from pixels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from nearfield_run import HERE,read,sha
from nearfield_data import SPLITS
from nearfield_fit import analyze,validate


def register(image,reference):
    for im in (image,reference):
        validate(im)
    warp = np.eye(2,3,dtype=np.float32)
    try:
        corr,warp = cv2.findTransformECC(image,reference,warp,cv2.MOTION_TRANSLATION,
                                        (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,1e-5),
                                        None,5)
    except cv2.error:
        return reference,[],False
    shift = warp[:,2]
    if not np.isfinite(warp).all() or not np.isfinite(corr) or np.max(abs(shift))>4:
        return reference,[],False
    if np.linalg.norm(shift)<.18:
        return reference,shift.tolist(),True
    aligned = cv2.warpAffine(reference,warp,image.shape[::-1],flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REFLECT_101)
    return aligned,shift.tolist(),True


def infer(job):
    folder,r = job
    image = read(folder,r['query'],r['sha256'])
    ref = read(folder,r['ref'],r['ref_sha256'])
    aligned,shift,valid = register(image,ref)
    result = analyze(image,aligned)
    return dict(key=r['key'],shift=shift,valid=valid,xy=result['adaptive'],choice=result['choice'])


def run(data,out,workers):
    base = json.loads((out/'lock.json').read_text())
    stamp = dict(base=sha(out/'lock.json'),register=sha(HERE/'nearfield_register.py'))
    with (out/'registration.json').open('x') as f:
        json.dump(stamp,f,indent=2)
    for split in SPLITS:
        source = data/(split+'.jsonl')
        if (sha(source)!=base['data'][split] or sha(HERE/'nearfield_register.py')!=stamp['register']
                or any(sha(HERE/k)!=v for k,v in base['code'].items())):
            raise ValueError('Changed experiment')
        jobs = [(data/split,{k:r[k] for k in ('key','query','ref','sha256','ref_sha256')})
                for r in map(json.loads,source.read_text().splitlines())]
        with ProcessPoolExecutor(workers) as pool,gzip.open(out/f'{split}_registered.jsonl.gz','xt') as f:
            for i,row in enumerate(pool.map(infer,jobs,chunksize=8)):
                f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                if (i+1)%100==0:
                    print(split,i+1,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=2)
    args = p.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        run(args.data,args.out,args.workers)
