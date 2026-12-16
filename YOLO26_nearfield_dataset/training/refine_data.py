"""V11 data. Use exact v10 paired fields plus an unseen intermediate post-sensor pattern."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from paired_field import frames,save,overlap,validate,SIDE

SPLITS = {'cal':range(920000,920016),'test':range(921000,921048),'transfer':range(922000,922020)}


def transfer(job):
    folder,seed = job
    rng = np.random.default_rng([seed,113])
    y,x = np.indices((SIDE,SIDE))
    strength = rng.uniform(.009,.028)
    offset = gaussian_filter(rng.normal(size=x.shape),1.15)
    offset *= .006/offset.std()
    # Perturb digital intensity after readout, not the optical propagation.
    for _ in range(3):
        theta = rng.uniform(0,np.pi)
        u = x*np.cos(theta)+y*np.sin(theta)
        v = y*np.cos(theta)-x*np.sin(theta)
        phase = rng.uniform(.35,1.1)*u+1.7*np.sin(v/14)+rng.uniform(0,2*np.pi)
        offset += strength*np.cos(phase)
    rows = []
    for r,a in frames(seed):
        if r['field']!='smooth':
            continue
        l,t = r['origin']
        b = np.clip(np.rint(a+142*offset[t:t+256,l:l+256]),0,255).astype(np.uint8)
        r.update(field='shift',file=r['file'].replace('_smooth_','_shift_'),
                 pixels=hashlib.sha256(b.tobytes()).hexdigest())
        validate(r)
        if r['window']=='inside':
            inside = r,b
        else:
            overlap(*inside,r,b)
        Image.fromarray(b).save(folder/r['file'],compress_level=3)
        rows.append(r)
    return rows


def build(split,out,workers):
    out.mkdir(parents=True,exist_ok=False)
    generate = transfer if split=='transfer' else save
    with ProcessPoolExecutor(workers) as pool,(out/'test.jsonl').open('x') as f:
        for rows in pool.map(generate,[(out,s) for s in SPLITS[split]]):
            for r in rows:
                print(json.dumps(r,separators=(',',':')),file=f)
            print(rows[0]['seed'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=SPLITS)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=5)
    args=p.parse_args()
    build(args.split,args.out,args.workers)
