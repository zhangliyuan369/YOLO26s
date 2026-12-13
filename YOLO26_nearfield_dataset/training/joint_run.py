"""Calibrate amplitude gates and lock all rules before evaluating a new split."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from dense_detect import image, read_split
from dense_score import select, measure, aggregate
from evaluate_baseline import save_csv
from joint_data import SPEC
from joint_fit import FIXED, TUNED, METHODS, proposals
from train_yolo26_baseline import sha256, write_json
from weak_head import HERE, truth
from weak_predict import locate

GRID = [n/1000 for n in range(10,61,2)] + [1e6]


def infer(task):
    data, row, boxes = task
    gray = image(data,row)
    initial = [c[:2] for c in locate(gray,boxes)]
    return proposals(gray,boxes,initial)


def gate(preds, mode, threshold):
    if mode in FIXED:
        return preds[mode]
    return [v[:2] for v in preds[mode] if v[2] >= threshold]


def grade(row, pos):
    gt = truth(row)
    p = [[*v,1] for v in pos]
    score = measure(gt,p)
    weak = [e for e,s in zip(score['errors'],row['state']) if s=='W']
    return dict(seed=int(row['seed']),gap=int(row['gap_px']),z=int(row['z_mm']),
                count=len(gt),state=row['state'],weak=len(weak),
                weak_hits=sum(e is not None and e<=1 for e in weak),**score)


def signature(data, boxes):
    files = [data/'dataset.json',boxes/'run.json',HERE/'joint_fit.py',HERE/'joint_run.py',
             HERE/'weak_predict.py',HERE/'weak_features.py',HERE/'weak_head.py',
             HERE/'dense_v2/models/head4.npz',HERE/'dense_v2/results/lock.json',HERE/'dense_score.py']
    return {f.name:sha256(f) for f in files}


def choose(scan):
    thresholds = {}
    for m in TUNED:
        sweep = [{k:float(v) for k,v in r.items() if k!='method'} for r in scan if r['method']==m]
        if [s['threshold'] for s in sweep] != GRID:
            raise ValueError("Incorrect threshold grid")
        thresholds[m] = select(sweep)['threshold']
    return thresholds


def summarize(mode, rows):
    multi = [r for r in rows if r['count']>=2]
    groups = [('all',rows),('multi',multi)]
    for key in ('count','gap','z','seed','state'):
        source = rows if key=='count' else multi
        for v in sorted({r[key] for r in source}):
            groups.append((f'{key}_{v}',[r for r in source if r[key]==v]))
    for key,part in groups:
        yield dict(method=mode,group=key,**aggregate(part),
                   weak=sum(r['weak'] for r in part),weak_hits=sum(r['weak_hits'] for r in part))


def run(data, boxes, out, split, workers):
    sweep = out/'calibration.csv'
    stamp = signature(data,boxes)
    if split=='cal':
        out.mkdir(parents=True,exist_ok=False)
    else:
        lock = json.loads((out/'lock.json').read_text())
        with sweep.open() as f:
            thresholds = choose(list(csv.DictReader(f)))
        if (stamp!=lock['inputs'] or thresholds!=lock['thresholds'] or sha256(sweep)!=lock['sweep']):
            raise ValueError('Recalibrate after a change to the experiment')
        if (out/'eval_points.jsonl.gz').exists():
            raise FileExistsError("Use a new directory to retain the previous evaluation")
    meta = json.loads((boxes/'run.json').read_text())
    source = boxes/f'{split}.json'
    expected = json.loads((HERE/'dense_v1/boxes/run.json').read_text())['weights_sha256']
    if (meta['weights_sha256']!=expected or meta['data_sha256']!=stamp['dataset.json']
            or sha256(source)!=meta['outputs'][split]):
        raise ValueError('Wrong detector, data or predictions')
    frames = read_split(data,split,**SPEC)
    cache = json.loads(source.read_text())
    if {r['scene'] for r in frames}!=set(cache):
        raise ValueError("Missing or extra scenes")
    tasks = [(data, {k:r[k] for k in ('split','scene','sha256')}, cache[r['scene']]) for r in frames]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for pred in pool.map(infer,tasks,chunksize=5):
            results.append(pred)
            if len(results)%200==0:
                print(split, len(results), '/', len(tasks), flush=True)
    if split=='cal':
        scans = []
        for m in TUNED:
            for t in GRID:
                rows=[grade(r,gate(p,m,t)) for r,p in zip(frames,results,strict=True)]
                subset=[r for r in rows if r['count']>=2]
                scans.append(dict(method=m,threshold=t,frames=len(rows),fp3=sum(r['fp3'] for r in rows),
                                  exact1_multi=sum(r['exact1'] for r in subset),
                                  exact3_multi=sum(r['exact3'] for r in subset)))
        save_csv(sweep,scans)
        thresholds = choose(scans)
        write_json(out/'lock.json',dict(inputs=stamp,sweep=sha256(sweep),thresholds=thresholds))
        print('Locked',thresholds)
    report=[]
    with gzip.open(out/f'{split}_points.jsonl.gz','xt',encoding='utf8') as stream:
        for m in METHODS:
            rows=[]
            for r,p in zip(frames,results,strict=True):
                pos=gate(p,m,thresholds.get(m))
                rows.append(grade(r,pos))
                stream.write(json.dumps([m,r['scene'],pos],separators=(',',':'))+'\n')
            print(m,aggregate([r for r in rows if r['count']>=2]))
            report.extend(summarize(m,rows))
    save_csv(out/f'{split}_summary.csv',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=['cal','eval'])
    for key in ('data','boxes','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.data,args.boxes,args.out,args.split,args.workers)
