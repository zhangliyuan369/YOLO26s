"""Post hoc test of persistent or disappearing patterns in a historical reference."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from joint_audit import matched
from joint_stress import render
from nearfield_data import setup,textures
from nearfield_predict import predict
from nearfield_run import HERE,sha
from pair_distance_study import camera


def evaluate(path):
    folder = HERE/'dense_v6/results'
    lock = json.loads((folder/'lock.json').read_text())
    extra = json.loads((folder/'registration.json').read_text())
    if (any(sha(HERE/k)!=v for k,v in lock['code'].items())
            or extra['register']!=sha(HERE/'nearfield_register.py')):
        raise ValueError('Changed pipeline')
    rows = []
    for seed in range(815000,815024):
        center,_,direction,radii,angles,z,aspect = setup(seed)
        xy = center+np.array([[-.5],[.5]])*10*direction
        fields,noise,ref_noise = textures(seed)
        bg = fields['fixed'][0]
        blank = np.ones_like(bg)
        single = render(xy[:1],radii[:1],'C',angles[:1],z,aspect)
        pair = render(xy,radii,'CW',angles,z,aspect)
        for event,signal,count in [('absent',blank,0),('persistent',single,1),('neighbor',pair,2)]:
            image = camera(signal,bg,noise)
            for name,ref in [('clean',blank),('old',single)]:
                reference = camera(ref,bg,ref_noise)
                result = predict(image,reference)
                pts = result['candidates']
                c,ids,_ = matched(xy[:count],pts)
                old = int(any(np.linalg.norm(np.array(p)-xy[0])<=1 for p in pts))
                rows.append(dict(seed=seed,event=event,reference=name,exact1=c['exact1'],
                                 hits1=len(ids),fp3=c['fp3'],at_old=old,new_hit=int(1 in ids),
                                 registration_valid=int(result['registration_valid']),
                                 xy=json.dumps(xy.tolist()),positions=json.dumps(pts)))
    with path.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        evaluate(args.out)
