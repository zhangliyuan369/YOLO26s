"""Independent audit from stored coordinates. Only NumPy and SciPy required."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import gzip
import json
import zipfile

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent


def archive(folder):
    lock = json.loads((folder/'results/lock.json').read_text())
    def digest(data):
        return hashlib.sha256(data).hexdigest()
    assert digest((folder/'results/calibration.csv').read_bytes()) == lock['sweep']
    with zipfile.ZipFile(folder/'inputs.zip') as z:
        for root, name, key, ext in [('v3-data','dataset.json','splits','csv'),('v3-boxes','run.json','outputs','json')]:
            raw = z.read(f'{root}/{name}')
            assert digest(raw)==lock['inputs'][name]
            for split, sha in json.loads(raw)[key].items():
                assert digest(z.read(f'{root}/{split}.{ext}'))==sha
        rows = csv.DictReader(z.read('v3-data/eval.csv').decode().splitlines())
        labels = {r['scene']:r for r in rows}
        boxes = json.loads(z.read('v3-boxes/eval.json'))
    assert set(labels)==set(boxes) and len(labels)==1680
    return labels, boxes


def matched(xy, pred):
    p = np.array(pred).reshape(-1,2)
    assert np.isfinite(p).all()
    d = np.linalg.norm(xy[:,None]-p[None],axis=-1)
    def pairs(tol):
        cost = np.where(d<=tol,d,1000.)
        i,j = linear_sum_assignment(cost)
        ok = d[i,j]<=tol
        return i[ok],d[i[ok],j[ok]]
    one,_ = pairs(1)
    three,errs = pairs(3)
    n = len(xy)
    return dict(frames=1,sources=n,exact1=int(n==len(p)==len(one)),
                exact3=int(n==len(p)==len(three)),hits1=len(one),hits3=len(three),
                fp3=len(p)-len(three),over=int(len(p)>n)),one,errs


def coords(r):
    return np.array([[float(r[f'x{i+1}']),float(r[f'y{i+1}'])]
                     for i in range(int(r['count']))]).reshape(-1,2)


def audit(folder):
    labels,boxes=archive(folder)
    stats=defaultdict(Counter)
    errors=defaultdict(list)
    seen=set()
    with gzip.open(folder/'results/eval_points.jsonl.gz','rt') as file:
        for m,s,p in map(json.loads,file):
            assert (m,s) not in seen
            seen.add((m,s))
            row=labels[s]
            xy=coords(row)
            counts,ids,errs=matched(xy,p)
            counts['weak']=row['state'].count('W')
            counts['weak_hits']=sum(row['state'][i]=='W' for i in ids)
            n=len(xy)
            keys=['all',f'count_{n}']
            if n>=2:
                keys+=['multi','seed_'+row['seed'],'gap_'+row['gap_px'],'z_'+row['z_mm'],'state_'+row['state']]
            for group in keys:
                stats[m,group].update(counts)
                errors[m,group].extend(errs)
            if m=='corrected' and not counts['exact1']:
                print('Failure',s,'boxes',len(boxes[s]),'outputs',len(p))
    with (folder/'results/eval_summary.csv').open() as file:
        table={(r['method'],r['group']):r for r in csv.DictReader(file)}
    assert len(seen)==10080 and table.keys()==stats.keys()
    for k,row in table.items():
        assert all(int(row[name])==val for name,val in stats[k].items())
        if errors[k]:
            np.testing.assert_allclose([float(row['median3']),float(row['p95_3'])],
                                       np.percentile(errors[k],[50,95]))
    print(len(seen),'checks',len(stats),'summaries')
    seeds=sorted({k for _,k in stats if k.startswith('seed_')})
    assert len(seeds)==24
    for mode in ('v2','coherent','residual'):
        diff=np.array([stats['corrected',k]['exact1']-stats[mode,k]['exact1'] for k in seeds])/63
        boot=np.random.default_rng(13).choice(diff,(10000,len(seeds))).mean(1)
        print('vs',mode,'wins',sum(diff>0),'pp',round(100*diff.mean(),2),
              '95% bootstrap',np.round(100*np.quantile(boot,[.025,.975]),2))
    reference = {}
    for fname, methods in [('fft_controls.csv',('v2','coherent','corrected')),
                           ('phase_only.csv',('v2','coherent','amplitude','corrected'))]:
        control = defaultdict(Counter)
        ids = set()
        with (folder/'results'/fname).open() as file:
            for row in csv.DictReader(file):
                key = tuple(row[k] for k in ('method','aspect','seed','state','gap'))
                assert key not in ids and key[0] in methods
                ids.add(key)
                paired = (row['truth'], row['z_mm'])
                if fname == 'fft_controls.csv':
                    assert reference.setdefault(key[1:],paired)==paired
                else:
                    assert reference[key[1:]]==paired and row['phase_only']=='True'
                c,_,_ = matched(np.array(json.loads(row['truth'])),json.loads(row['positions']))
                assert all(int(row[k])==v for k,v in c.items() if k not in ('sources','frames'))
                assert int(row['outputs']) == c['hits3'] + c['fp3']
                c['no_boxes'] = int(row.get('boxes')=='0')
                c['empty'] = int(row['outputs']=='0')
                control[key[:2]].update(c)
        assert len(ids)==192*len(methods)
        for k,v in control.items():
            assert v['frames']==96
            print(fname,k,v['exact1'],'/',v['frames'],'hits1',v['hits1'],'FP3',v['fp3'],
                  'empty',v['empty'],'no boxes',v['no_boxes'] if fname=='phase_only.csv' else 'n/a')


def failures_v2(folder):
    with zipfile.ZipFile(folder/'inputs.zip') as z:
        rows = csv.DictReader(z.read('v2-data/eval.csv').decode().splitlines())
        labels = {r['scene']:r for r in rows if r['count']=='3'}
    counts=Counter()
    with gzip.open(folder/'results/centers.jsonl.gz','rt') as file:
        for m,s,p in map(json.loads,file):
            if m!='optical_xy' or s not in labels:
                continue
            c,_,_=matched(coords(labels[s]),p)
            if c['exact1']:
                continue
            counts['missing' if len(p)<3 else 'extra' if len(p)>3 else
                   'within_3_only' if c['exact3'] else 'outside_3']+=1
    print('v2 triple failures',counts)


if __name__=='__main__':
    failures_v2(HERE/'dense_v2')
    audit(HERE/'dense_v3')
