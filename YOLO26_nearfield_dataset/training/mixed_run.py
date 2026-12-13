"""Lock magnitude and phase-independent cutoffs on calibration data before scoring."""
import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from dense_detect import image, read_split
from dense_score import aggregate, measure, select
from evaluate_baseline import save_csv
from mixed_data import SPEC
from mixed_fit import MODES, candidates, gate
from train_yolo26_baseline import sha256, write_json
from weak_head import HERE, truth

GRID = dict(magnitude=[i/1000 for i in range(10,81,2)]+[1e6],
            rescue=[i/10000 for i in range(4,161,4)]+[1e6])


def signature(data, boxes):
    paths = ('mixed_run.py','mixed_fit.py','mixed_data.py','joint_fit.py','weak_head.py',
             'weak_predict.py','weak_features.py','dense_score.py','dense_localize.py',
             'dense_detect.py','dense_dataset.py','ring_center_study.py','dense_v2/models/head4.npz',
             'dense_v2/results/lock.json','pair_distance_study.py')
    return {**{p:sha256(HERE/p) for p in paths},'dataset.json':sha256(data/'dataset.json'),
            'run.json':sha256(boxes/'run.json')}


def infer(task):
    root, row, boxes = task
    return candidates(image(root,row),boxes)


def calibrate(rows, predictions):
    labels = [truth(row) for row in rows]
    for mode, thresholds in GRID.items():
        for t in thresholds:
            fp = fp_blank = success = near = 0
            for gt, pred in zip(labels,predictions,strict=True):
                pts = gate(pred,mode,{mode:t})
                score = measure(gt,[[*p,1] for p in pts])
                fp += score['fp3']
                if len(gt)>=2:
                    success += score['exact1']
                    near += score['exact3']
                elif not len(gt):
                    fp_blank += score['fp3']
            yield dict(method=mode,threshold=t,frames=len(rows),fp3=fp,fp_blank=fp_blank,
                       exact1_multi=success,exact3_multi=near)


def choose(sweep):
    thresholds = {}
    for mode,expected in GRID.items():
        rows = [{k:float(v) for k,v in r.items() if k!='method'} for r in sweep if r['method']==mode]
        if [r['threshold'] for r in rows]!=expected:
            raise ValueError('Incomplete calibration')
        thresholds[mode] = select([r for r in rows if not r['fp_blank']])['threshold']
    return thresholds


def groups(rows):
    multi = [r for r in rows if r['count']>=2]
    yield 'all',rows
    yield 'multi',multi
    for k,subset in [('family',multi),('gap',multi),('count',rows),('seed',multi),
                     ('noise',multi),('no_box',multi),('no_init',multi)]:
        for v in sorted({r[k] for r in subset}):
            yield f'{k}_{v}',[r for r in subset if r[k]==v]


def run(data, boxes, out, split, workers):
    sig = signature(data,boxes)
    sweep = out/'calibration.csv'
    if split=='cal':
        out.mkdir(parents=True,exist_ok=False)
    else:
        lock = json.loads((out/'lock.json').read_text())
        with sweep.open() as f:
            thresholds = choose(list(csv.DictReader(f)))
        if lock!=dict(inputs=sig,thresholds=thresholds,sweep=sha256(sweep)):
            raise ValueError('Calibration changed')
        if (out/'eval.jsonl.gz').exists():
            raise FileExistsError('Use a fresh experiment directory')
    meta = json.loads((boxes/'run.json').read_text())
    cache = boxes/f'{split}.json'
    detector = json.loads((HERE/'dense_v1/boxes/run.json').read_text())['weights_sha256']
    if (sha256(cache)!=meta['outputs'][split] or meta['data_sha256']!=sig['dataset.json']
            or meta['weights_sha256']!=detector or meta['conf']!=.25):
        raise ValueError('Detection cache mismatch')
    frames = read_split(data,split,**SPEC)
    detections = json.loads(cache.read_text())
    if set(detections)!={r['scene'] for r in frames}:
        raise ValueError('Scene mismatch')
    tasks = [(data,{k:r[k] for k in ('scene','split','sha256')},detections[r['scene']]) for r in frames]
    predictions = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for p in pool.map(infer,tasks,chunksize=5):
            predictions.append(p)
            if len(predictions)%200==0:
                print(split,len(predictions),flush=True)
    if split=='cal':
        scan = list(calibrate(frames,predictions))
        thresholds = choose(scan)
        save_csv(sweep,scan)
        write_json(out/'lock.json',dict(inputs=sig,thresholds=thresholds,sweep=sha256(sweep)))
        print('Locked',thresholds)
    report = []
    with gzip.open(out/f'{split}.jsonl.gz','xt') as f:
        for r,p in zip(frames,predictions,strict=True):
            outputs = {m:gate(p,m,thresholds) for m in MODES}
            f.write(json.dumps([r['scene'],outputs],separators=(',',':'),allow_nan=False)+'\n')
        for mode in MODES:
            rows = []
            for r,p in zip(frames,predictions,strict=True):
                s = r['scene']
                pts = gate(p,mode,thresholds)
                c = measure(truth(r),[[*v,1] for v in pts])
                rows.append(dict(seed=int(r['seed']),count=int(r['count']),family=r['family'],
                                 gap=int(r['gap_px']),noise=int(r['noise_scale']),
                                 no_box=int(not detections[s]),no_init=int(not p['v2']),**c))
            for name,part in groups(rows):
                summary = aggregate(part)
                report.append(dict(method=mode,group=name,**summary))
                if name=='multi':
                    print(mode,summary)
    save_csv(out/f'{split}_summary.csv',report)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split',choices=['cal','eval'])
    for key in ('data','boxes','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.data,args.boxes,args.out,args.split,args.workers)
