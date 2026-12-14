"""Independently grade raw Dense-v5 coordinates and recompute paired comparisons."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from joint_audit import matched

ROOT = Path(__file__).resolve().parent/'dense_v5'
METHODS = ('opt_circle','opt_ellipse','yolo_circle','yolo_ellipse')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(data,results,split):
    lock = json.loads((results/'lock.json').read_text())
    for name,value in lock['files'].items():
        assert digest((ROOT.parent/name).read_bytes())==value,name
    with zipfile.ZipFile(data/'inputs.zip') as z:
        raw = z.read(split+'.jsonl')
        assert digest(raw)==lock['data'][split]
        rows = list(map(json.loads,raw.splitlines()))
    seeds = range(713000,713008) if split=='cal' else range(714000,714024)
    cases = [(0,1.),(12,1.),(12,1.35),(20,1.),(20,1.35)]
    assert [(r['seed'],r['gap'],r['aspect']) for r in rows]==[(s,g,a) for s in seeds for g,a in cases]
    assert len(set(r['sha256'] for r in rows))==len(rows)
    for i in range(0,len(rows),5):
        assert rows[i]['sources']==[]
        for j in (1,3):
            assert rows[i+j]['sources']==rows[i+j+1]['sources']
    with gzip.open(results/(split+'.jsonl.gz'),'rt') as f:
        frames = list(map(json.loads,f))
    assert [r['scene'] for r in rows]==[r['scene'] for r in frames]
    return zip(rows,frames,strict=True)


def report(data,results,split):
    groups = defaultdict(list)
    paired = defaultdict(dict)
    families = defaultdict(lambda:[0,0])
    for r,p in load(data,results,split):
        gt = np.array([[s['x'],s['y']] for s in r['sources']]).reshape(-1,2)
        for m in METHODS:
            front,shape = m.split('_')
            pts = p[m]['xy']
            c,ids,errs = matched(gt,pts)
            anchors = p[front]['anchors']
            first,second = p[front]['ms'],p[m]['fit_ms']
            assert 0<=first<1e6 and 0<=second<1e6
            c.update(errs=errs,anchors=len(anchors),first=first,fit=second,ms=first+second)
            keys = ['all']
            if len(gt):
                name = 'round' if r['aspect']==1 else 'elliptic'
                keys.extend(('multi',name,'gap_'+str(r['gap']),name+'_'+str(r['gap'])))
                paired[m][r['scene']] = (r['seed'],c['exact1'])
                for j,s in enumerate(r['sources']):
                    a = families[m,s['family']]
                    a[0] += int(j in ids)
                    a[1] += 1
            else:
                keys.append('blank')
            for key in keys:
                groups[m,key].append(c)
    table = []
    for (m,k),rows in sorted(groups.items()):
        err = np.concatenate([r['errs'] for r in rows])
        total = {key:sum(r[key] for r in rows) for key in ('frames','sources','exact1','exact3','hits1','hits3','fp3','anchors')}
        timing = {key+'_p50':round(float(np.median([r[key] for r in rows])),3)
                  for key in ('first','fit','ms')}
        p95 = float(np.percentile([r['ms'] for r in rows],95))
        table.append(dict(method=m,group=k,**total,median3=round(float(np.median(err)),6) if len(err) else '',
                          p95_3=round(float(np.percentile(err,95)),6) if len(err) else '',
                          **timing,ms_p95=round(p95,3)))
    for a,b in [('opt_ellipse','opt_circle'),('yolo_ellipse','yolo_circle'),('opt_ellipse','yolo_ellipse')]:
        diffs = defaultdict(list)
        for name,(seed,value) in paired[a].items():
            diffs[seed].append(value-paired[b][name][1])
        delta = np.mean(list(diffs.values()),axis=1)
        boot = np.random.default_rng(714).choice(delta,(10000,len(delta))).mean(1)
        print(split,a,'vs',b,'pp',round(100*delta.mean(),2),np.round(100*np.quantile(boot,[.025,.975]),2))
    return table,[dict(method=m,family=k,hits1=a,sources=b) for (m,k),(a,b) in sorted(families.items())]


def audit(out,write):
    for split in ('cal','eval'):
        tables = report(ROOT,out,split)
        for suffix,rows in zip(('summary','families'),tables,strict=True):
            src = out/f'{split}_{suffix}.csv'
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
            if write:
                with src.open('x',newline='') as f:
                    f.write(buffer.getvalue())
            else:
                assert src.read_text()==buffer.getvalue(),src
        print(split,'verified',sum(r['frames'] for r in tables[0] if r['group']=='all'),'predictions')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    parser.add_argument('--write',action='store_true',help='Create summaries in a new experiment directory')
    args = parser.parse_args()
    audit(args.results,args.write)
