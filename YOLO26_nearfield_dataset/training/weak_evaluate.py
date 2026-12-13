"""Select thresholds on v2-cal only. Score a disjoint seed set exactly once per output."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from dense_audit import read
from dense_score import measure, select, aggregate, BUDGET
from dense_v2_data import SPLITS, read as scenes
from evaluate_baseline import save_csv
from train_yolo26_baseline import sha256, write_json
from weak_head import HERE, predict, restore, load, truth

METHODS = ('box','v1_fixed','relative','local_mad','linear','gray','gray_wide','optical_score','optical_xy','score_at_xy')


def outputs(model, features, points):
    pos = points[:,:2]
    mono = predict(restore(model,1), features[:,:1])
    wide = predict(restore(model,1,158), features[:,:1])
    optical = predict(restore(model,4), features)
    return {
        'v1_fixed':(points[:,2], pos), 'relative':(points[:,2], pos),
        'local_mad':(points[:,3], pos), 'linear':(points[:,2], points[:,4:6]),
        'gray':(mono[:,0],pos+mono[:,1:]),
        'gray_wide':(wide[:,0],pos+wide[:,1:]),
        'score_at_xy':(optical[:,0],pos),
        'optical_score':(optical[:,0],pos),
        'optical_xy':(optical[:,0],pos+optical[:,1:])}


def dataset(args, split):
    rows, counts, pts, x = load(args.cache,split,args.data)
    if rows != scenes(args.data,split):
        raise ValueError("Manifest mismatch")
    info = json.loads((args.boxes/'run.json').read_text())
    with np.load(args.cache/f'{split}.npz') as arr:
        if not (info['data_sha256']==sha256(args.data/'dataset.json') and
                info['weights_sha256']==arr['detector'].item() and
                sha256(args.boxes/f'{split}.json')==arr['predictions'].item()==info['outputs'][split]):
            raise ValueError("Detector cache mismatch")
    boxes = json.loads((args.boxes/f'{split}.json').read_text())
    rect = [boxes[r['scene']] for r in rows]
    b = np.array([v for group in rect for v in group]).reshape(-1,5)
    variants = outputs(args.models,x,pts)
    variants['box'] = (b[:,4],(b[:,:2]+b[:,2:4])/2)
    for method in METHODS:
        score, xy = variants[method]
        sizes = list(map(len,rect)) if method=='box' else counts
        if not np.isfinite(xy).all() or not np.isfinite(score).all():
            raise ValueError("Nonfinite outputs")
        yield method, rows, score, xy, sizes


def grid(method):
    if method=='box':
        return np.array([.25])
    if method=='v1_fixed':
        return np.array([.35])
    if method=='local_mad':
        return np.r_[np.arange(0,40.1,.25),np.geomspace(42,1e5,32),1e12]
    return np.r_[np.arange(1,101)/100,1.01]


def sweep(rows, counts, scores, xy, thresholds):
    exact1 = np.zeros(len(thresholds),int)
    exact3 = np.zeros_like(exact1)
    fp = np.zeros_like(exact1)
    start = 0
    for row, n in zip(rows,counts,strict=True):
        sl = slice(start,start+n)
        start += n
        keep = scores[sl,None] >= thresholds[None,:]
        count = keep.sum(0)
        gt = truth(row)
        d = np.linalg.norm(gt[:,None]-xy[None,sl],axis=-1)
        hits3 = ((d<=3).astype(int) @ keep > 0).sum(0)
        fp += count-hits3
        if len(gt)>1:
            hits1 = ((d<=1).astype(int) @ keep > 0).sum(0)
            exact1 += (count==len(gt)) & (hits1==len(gt))
            exact3 += (count==len(gt)) & (hits3==len(gt))
    assert start == len(xy)
    return [dict(threshold=float(t),frames=len(rows),exact1_multi=int(a),exact3_multi=int(b),fp3=int(c))
            for t,a,b,c in zip(thresholds,exact1,exact3,fp,strict=True)]


def signature(args):
    files = [args.data/'dataset.json',args.boxes/'run.json',args.models/'fit.json',
             args.models/'head1.npz',args.models/'head1_158.npz',args.models/'head4.npz',HERE/'weak_features.py',
             HERE/'weak_evaluate.py',HERE/'weak_head.py',HERE/'dense_score.py']
    return {p.name:sha256(p) for p in files}


def choose(records):
    result = {}
    for m in METHODS:
        subset = [{k:float(v) for k,v in r.items() if k!='mode'} for r in records if r['mode']==m]
        if [r['threshold'] for r in subset] != grid(m).tolist():
            raise ValueError('Wrong threshold grid')
        result[m] = (subset[0] if len(subset)==1 else select(subset))['threshold']
    result['score_at_xy'] = result['optical_xy']
    return result


def calibrate(args):
    args.out.mkdir(parents=True,exist_ok=False)
    rows = []
    for m, meta, scores, xy, counts in dataset(args,'cal'):
        sweep_rows = sweep(meta,counts,scores,xy,grid(m))
        rows.extend(dict(mode=m,**r) for r in sweep_rows)
    save_csv(args.out/'sweep.csv',rows)
    chosen = choose(rows)
    write_json(args.out/'lock.json',dict(thresholds=chosen,inputs=signature(args),budget=BUDGET,
                                         sweep=sha256(args.out/'sweep.csv')))
    print('Calibrated',chosen)


def evaluate(args):
    lock = json.loads((args.out/'lock.json').read_text())
    scan = args.out/'sweep.csv'
    if (lock['inputs'] != signature(args) or lock['sweep'] != sha256(scan)
            or lock['thresholds'] != choose(read(scan)) or lock['budget'] != BUDGET):
        raise ValueError("Frozen calibration no longer matches")
    groups = []
    with gzip.open(args.out/'centers.jsonl.gz','xt',encoding='utf-8') as stream:
        for m, meta, scores, xy, counts in dataset(args,'eval'):
            t = lock['thresholds'][m]
            start = 0
            rows = []
            for r,n in zip(meta, counts, strict=True):
                sl = slice(start,start+n)
                start += n
                pred = np.column_stack((xy[sl],scores[sl]))[scores[sl]>=t]
                gt = truth(r)
                res = measure(gt,pred)
                mixed = r['state'] in ('CW','WC')
                weak = res['errors'][r['state'].index('W')] if mixed else None
                rows.append(dict(seed=int(r['seed']), gap=int(r['gap_px']), count=len(gt),
                                 z=int(r['z_mm']), mixed=mixed, weak1=int(weak is not None and weak<=1),**res))
                stream.write(json.dumps([m,r['scene'],pred[:,:2].tolist()],separators=(',',':'))+'\n')
            multi = [r for r in rows if r['count']>1]
            parts = [('all',rows),('multi',multi)]
            for field in ('count','gap','seed','z'):
                subset = rows if field=='count' else multi
                parts.extend((f'{field}_{v}',[r for r in subset if r[field]==v])
                             for v in sorted({r[field] for r in subset}))
            for label, part in parts:
                groups.append(dict(mode=m,group=label,**aggregate(part),
                                   mixed=sum(r['mixed'] for r in part),weak1=sum(r['weak1'] for r in part)))
            print(m, aggregate(multi))
    save_csv(args.out/'summary.csv',groups)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['calibrate','evaluate'])
    for name in ('cache','models','data','boxes','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    (calibrate if args.action=='calibrate' else evaluate)(args)
