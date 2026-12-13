"""Post-lock controls. Remove all boxes on v4 or replay historical v3 scenes."""
import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import torch
from threadpoolctl import threadpool_limits

import joint_data
import mixed_data
from dense_detect import read_split
from dense_score import aggregate, measure
from evaluate_baseline import save_csv
from mixed_fit import gate
from mixed_run import infer
from train_yolo26_baseline import sha256
from weak_head import HERE, truth


def run(data, boxes, out, workers):
    historical = boxes is not None
    lock = json.loads((HERE/'dense_v4/results/lock.json').read_text())
    for k,digest in lock['inputs'].items():
        if k not in ('dataset.json','run.json') and sha256(HERE/k)!=digest:
            raise ValueError(f'Changed {k}')
    spec = joint_data.SPEC if historical else mixed_data.SPEC
    reference = json.loads((HERE/'dense_v3/results/lock.json').read_text()) if historical else lock
    if sha256(data/'dataset.json')!=reference['inputs']['dataset.json']:
        raise ValueError('Unexpected data manifest')
    frames = read_split(data,'eval',**spec)
    if historical:
        run_file = boxes/'run.json'
        if (sha256(run_file)!=reference['inputs']['run.json']
                or sha256(boxes/'eval.json')!=json.loads(run_file.read_text())['outputs']['eval']):
            raise ValueError('Use the archived v3 boxes')
        cache = json.loads((boxes/'eval.json').read_text())
    else:
        cache = {r['scene']:[] for r in frames}
    tasks = [(data,{k:r[k] for k in ('scene','split','sha256')},cache[r['scene']]) for r in frames]
    out.mkdir(parents=True,exist_ok=True)
    name = 'history' if historical else 'optical'
    scores = []
    with gzip.open(out/(name+'.jsonl.gz'),'xt') as f, ProcessPoolExecutor(workers) as pool:
        for row,p in zip(frames,pool.map(infer,tasks,chunksize=6),strict=True):
            pts = gate(p,'rescue',lock['thresholds'])
            f.write(json.dumps([row['scene'],pts],separators=(',',':'),allow_nan=False)+'\n')
            c = measure(truth(row),[[*v,1] for v in pts])
            scores.append(dict(count=int(row['count']),seed=row['seed'],**c))
            if len(scores)%400==0:
                print(name,len(scores),flush=True)
    multi = [r for r in scores if r['count']>=2]
    parts = [('multi',multi),('all',scores)]
    for n in range(5):
        parts.append((f'count_{n}',[r for r in scores if r['count']==n]))
    report = [dict(group=k,**aggregate(rows)) for k,rows in parts]
    print(name,report[0])
    save_csv(out/(name+'_summary.csv'),report)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('--v3-boxes',type=Path,help='Use only with v3 data, omitted for v4 optical control')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.data,args.v3_boxes,args.out,args.workers)
