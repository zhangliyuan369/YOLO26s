"""Re-score archived ring candidates without importing the detector or renderer."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from joint_audit import matched

ROOT = Path(__file__).resolve().parent/'dense_v6'
MODES = ['v5']+[f'{prefix}_{shape}' for prefix in ('single','paired')
                for shape in ('circle','ellipse','adaptive')]+['registered_adaptive']


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(split,results):
    stamp = json.loads((results/'lock.json').read_text())
    for k,v in stamp['code'].items():
        assert digest((ROOT.parent/k).read_bytes())==v,k
    with zipfile.ZipFile(ROOT/'inputs.zip') as z:
        raw = z.read(split+'.jsonl')
    assert digest(raw)==stamp['data'][split]
    rows = list(map(json.loads,raw.splitlines()))
    seeds = range(813000,813008) if split=='dev' else range(814000,814032)
    assert {r['seed'] for r in rows}==set(seeds)
    assert len({r['key'] for r in rows})==len(rows)==39*len(seeds)
    assert len({r['sha256'] for r in rows})==26*len(seeds)
    assert len({r['ref_sha256'] for r in rows})==3*len(seeds)
    assert not ({r['sha256'] for r in rows}&{r['ref_sha256'] for r in rows})
    with gzip.open(results/(split+'.jsonl.gz'),'rt') as f:
        preds = list(map(json.loads,f))
    assert [r['key'] for r in rows]==[p['key'] for p in preds]
    extra = json.loads((results/'registration.json').read_text())
    assert extra['register']==digest((ROOT.parent/'nearfield_register.py').read_bytes())
    assert extra['base']==digest((results/'lock.json').read_bytes())
    with gzip.open(results/(split+'_registered.jsonl.gz'),'rt') as f:
        reg = list(map(json.loads,f))
    offsets = defaultdict(list)
    for row,p,a in zip(rows,preds,reg,strict=True):
        assert row['key']==a['key']
        p['registered'] = dict(choice=a['choice'],adaptive=a['xy'])
        if a['valid']:
            expected = np.array([1.5,-1.]) if row['background']=='shift' else np.zeros(2)
            offsets[row['background']].append(float(np.linalg.norm(expected-a['shift'])))
        else:
            assert a['xy']==p['paired']['adaptive']
    for bg,err in offsets.items():
        print(split,bg,'valid',len(err),'shift error median/p95',np.round(np.percentile(err,[50,95]),4))
    seen = {}
    for r,p in zip(rows,preds,strict=True):
        query = (r['sha256'],r['xy'],p['v5'],p['single'])
        if r['background']=='shift':
            assert seen[r['query']]==query
        else:
            assert r['query'] not in seen
            seen[r['query']] = query
        if r['gap']:
            np.testing.assert_allclose(np.linalg.norm(np.subtract(*r['xy'])),r['gap'],atol=1e-8)
        for branch in ('paired','single'):
            pred = p[branch]
            assert pred['adaptive']==pred.get(pred['choice'],[])
    return zip(rows,preds,strict=True)


def points(p,method):
    if method=='v5':
        return p['v5']
    name,shape = method.split('_')
    return p[name][shape]


def summarize(split,results):
    stats,by_scene = defaultdict(list),defaultdict(dict)
    for r,p in read(split,results):
        xy = np.array(r['xy']).reshape(-1,2)
        n = len(xy)
        groups = ['all',('empty','single','pair')[n]]
        if n:
            groups += ['positive',r['region'],'state_'+r['state']]
        if n==2:
            groups += [f"gap_{r['gap']}",'pair_'+r['region'],
                       'pair_ellipse' if r['aspect']>1 else 'pair_circle']
        for mode in MODES:
            pts = points(p,mode)
            assert all(0<=x<256 and 0<=y<256 for x,y in pts)
            c,ids,errors = matched(xy,pts)
            c.update(alarms=int(c['fp3']>0),misses=n-c['hits1'],err=errors,
                     ellipse=int(mode.endswith('adaptive') and p[mode.split('_')[0]]['choice']=='ellipse'))
            for g in groups:
                stats[mode,r['background'],g].append(c)
            if n==2:
                by_scene[mode,r['background']][r['seed'],r['region'],r['gap']] = c['exact1']
    summary = []
    for (method,bg,group),rows in sorted(stats.items()):
        totals = {key:sum(r[key] for r in rows) for key in
                  ('frames','sources','exact1','exact3','hits1','hits3','fp3','alarms','misses','ellipse')}
        err = np.concatenate([c['err'] for c in rows])
        summary.append(dict(method=method,bg=bg,group=group,**totals,
                            median3=round(float(np.median(err)),6) if err.size else '',
                            p95_3=round(float(np.percentile(err,95)),6) if err.size else ''))
    print(split,len(summary),'groups')
    for method,bg,base,other in [
        ('registered_adaptive','shift','paired_adaptive','shift'),
        ('registered_adaptive','shift','paired_adaptive','fixed'),
        ('single_adaptive','fixed','v5','fixed'),
        ('paired_adaptive','fixed','single_adaptive','fixed'),
        ('paired_adaptive','shift','paired_adaptive','fixed'),
        ('paired_adaptive','fixed','paired_circle','fixed'),
        ('paired_adaptive','fixed','paired_ellipse','fixed')]:
        groups = defaultdict(list)
        for key,value in by_scene[method,bg].items():
            groups[key[0]].append(value-by_scene[base,other][key])
        assert all(len(v)==8 for v in groups.values())
        diff = np.mean(list(groups.values()),axis=1)
        boot = np.random.default_rng(814).choice(diff,(10000,len(diff))).mean(1)
        print(method,bg,'vs',base,other,'pp',round(diff.mean()*100,2),
              np.round(100*np.percentile(boot,[2.5,97.5]),2))
    return summary


def history(results):
    groups = defaultdict(list)
    seen = set()
    xy_by_seed = {}
    with (results/'history.csv').open() as f:
        for row in csv.DictReader(f):
            seed = int(row['seed'])
            key = (row['event'],row['reference'])
            assert seed in range(815000,815024) and (seed,key) not in seen
            assert row['reference'] in ('clean','old')
            assert xy_by_seed.setdefault(seed,row['xy'])==row['xy']
            seen.add((seed,key))
            count = dict(absent=0,persistent=1,neighbor=2)[row['event']]
            xy = np.array(json.loads(row['xy']))
            pts = json.loads(row['positions'])
            c,ids,_ = matched(xy[:count],pts)
            old = int(any(np.linalg.norm(np.array(p)-xy[0])<=1 for p in pts))
            metrics = dict(exact1=c['exact1'],hits1=c['hits1'],fp3=c['fp3'],at_old=old,new_hit=int(1 in ids))
            assert all(int(row[k])==v for k,v in metrics.items())
            groups[key].append(metrics)
    assert len(seen)==144
    for k,g in groups.items():
        print(k,{m:sum(row[m] for row in g) for m in g[0]})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    if (args.results/'history.csv').exists():
        history(args.results)
    for split in ('dev','eval'):
        rows = summarize(split,args.results)
        buf = io.StringIO()
        writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        output = args.results/(split+'_summary.csv')
        if args.write:
            with output.open('x',newline='') as f:
                f.write(buf.getvalue())
        else:
            assert output.read_text()==buf.getvalue()
