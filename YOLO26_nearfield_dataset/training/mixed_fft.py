"""Replay paired v3 FFT controls, retaining exact v3 reference coordinates."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from ultralytics import YOLO

from dense_score import measure
from evaluate_baseline import CLASSES, CONF, save_csv
from joint_stress import camera, layout, render
from mixed_fit import candidates, gate
from train_yolo26_baseline import sha256
from weak_head import HERE


def replay(weights, out):
    if out.exists():
        raise FileExistsError(out)
    lock = json.loads((HERE/'dense_v4/results/lock.json').read_text())
    for k,v in lock['inputs'].items():
        if k not in ('dataset.json','run.json') and sha256(HERE/k)!=v:
            raise ValueError(f'Changed {k}')
    if sha256(weights)!=json.loads((HERE/'dense_v1/boxes/run.json').read_text())['weights_sha256']:
        raise ValueError('Use the original trained best.pt')
    model = YOLO(str(weights))
    if model.names!=dict(enumerate(CLASSES)):
        raise ValueError('Unexpected classes')
    results = []
    for phase_only,filename in [(False,'fft_controls.csv'),(True,'phase_only.csv')]:
        with (HERE/'dense_v3/results'/filename).open() as f:
            refs = [r for r in csv.DictReader(f) if r['method']=='corrected']
        for seed in range(515000,515012):
            origin,uv,radii,bg,noise,_ = layout(seed)
            rng = np.random.default_rng([seed,311])
            theta = rng.uniform(0,np.pi,4)
            z = rng.uniform(85,135)
            rows = [r for r in refs if int(r['seed'])==seed]
            images = []
            for r in rows:
                n = len(r['state'])
                xy = origin+uv[:n]*int(r['gap'])
                np.testing.assert_array_equal(xy,json.loads(r['truth']))
                assert z==float(r['z_mm'])
                pattern = render(xy,radii[:n],r['state'],theta[:n],z,float(r['aspect']),
                                 phase_only=phase_only)
                images.append(camera(pattern,bg,noise))
            detections = model.predict([np.repeat(g[:,:,None],3,axis=2) for g in images],
                                       imgsz=256,device='cpu',half=False,rect=False,
                                       conf=.001,max_det=300,verbose=False)
            for gray,r,result in zip(images,rows,detections,strict=True):
                boxes = [[*b,s] for *b,s,c in result.boxes.data.tolist() if int(c)==0 and s>=CONF]
                pred = candidates(gray,boxes)
                np.testing.assert_allclose(pred['v3'],json.loads(r['positions']),atol=1e-5)
                pts = gate(pred,'rescue',lock['thresholds'])
                scores = measure(np.array(json.loads(r['truth'])),[[*v,1] for v in pts])
                scores.pop('errors')
                keys = {k:r[k] for k in ('seed','z_mm','gap','state','aspect')}
                results.append(dict(phase_only=int(phase_only),**keys,**scores,positions=json.dumps(pts)))
            print(phase_only,seed,flush=True)
    save_csv(out,results)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        replay(args.weights,args.out)
