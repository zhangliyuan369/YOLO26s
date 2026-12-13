"""Post-hoc failure attribution for mixed pairs. Does not change inference."""
import json
from pathlib import Path

import cv2
import numpy as np

from dense_detect import image, read_split
from dense_localize import localize
from dense_audit import read
from evaluate_baseline import save_csv
from train_yolo26_baseline import sha256


def run(data, out):
    package = Path(__file__).parent/'dense_v1'
    run = json.loads((package/'boxes/run.json').read_text())
    if sha256(data/'dataset.json') != run['data_sha256']:
        raise ValueError('Dataset mismatch')
    boxes = json.loads((package/'boxes/eval.json').read_text())
    lock = json.loads((package/'results/lock.json').read_text())
    threshold = lock['thresholds']['fusion']
    cache = {r['scene']: json.loads(r['centers']) for r in read(package/'results/scores.csv.gz')
             if r['mode']=='fusion'}
    rows = []
    for r in read_split(data,'eval'):
        if r['state'] not in ('CW','WC'):
            continue
        name = r['scene']
        b = boxes[name]
        candidates = localize(image(data,r), b)['fusion']
        selected = [p[:2] for p in candidates if p[2] >= threshold]
        np.testing.assert_allclose(selected, cache[name], atol=1e-4, rtol=0)
        for j, strength in enumerate(r['state'],1):
            x, y = float(r[f'x{j}']), float(r[f'y{j}'])
            inside = any(l<=x<h and t<=y<k for l,t,h,k,_ in b)
            nearby = max([s for u,v,s in candidates if np.hypot(x-u, y-v)<=1], default=0.)
            rows.append(dict(scene=name,gap=r['gap_px'],z=r['z_mm'],strength=strength,
                             inside=int(inside),candidate1=int(nearby>0),pass1=int(nearby>=threshold),
                             relative_score=nearby))
    save_csv(out, rows)
    for g in ('14','20','32'):
        for strength in ('C','W'):
            group=[r for r in rows if r['gap']==g and r['strength']==strength]
            print(g,strength,len(group),[sum(r[k] for r in group) for k in ('inside','candidate1','pass1')])


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    cv2.setNumThreads(1)
    run(args.data,args.out)
