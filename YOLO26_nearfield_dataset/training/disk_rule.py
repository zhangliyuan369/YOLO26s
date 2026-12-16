"""Primary frozen comparisons use only v11 thresholds. Local calibration is secondary."""
import argparse
import json
from pathlib import Path

import numpy as np
from joint_audit import matched
from refine_rescue import rescue
from tangent_rule import HERE,sha,records

ROOT=HERE/'dense_v12'
CUTS=json.loads((HERE/'dense_v11/results/followup.json').read_text())['cuts']
PRIMARY=('v10','gain','after','after_gain','joint','before_gain','early_joint')
BASES=('heat','optics','restored')
NETS=(871001,871002,871003)


def baseline(p,name,costs):
    cut,extra=costs
    if name=='heat':
        return [v[:2] for v in p[name] if v[2]>=cut]
    best,score=[],0.
    for r in p[name]:
        val=r['gain']-len(r['xy'])*(cut+extra*(r['shape']=='ellipse'))
        if val>score:
            best,score=r['xy'],val
    return best


def choose(p,method,settings):
    if method in PRIMARY:
        return rescue(p,method,CUTS)
    return baseline(p,method,settings[method])


def tune(rows):
    assert len(rows)==504 and {r['seed'] for r in rows}==set(range(930000,930018))
    costs={}
    for name in BASES:
        grid=[(t/100,0.) for t in range(3,101)] if name=='heat' else [
            (t,c) for t in (.005,.01,.02,.04,.06,.08,.10,.15,.20,.30,.40,.50,.70,1.,1.5,2.,4.)
            for c in (0.,.005,.015,.04,.1)]
        candidates=[]
        for cut,extra in grid:
            counts=[0,0,0]
            over=0
            for r in rows:
                xy=np.asarray(r['xy']).reshape(-1,2)
                n=len(xy)
                q=baseline(r['pred'],name,(cut,extra))
                if n==1 and len(q)>1:
                    over+=1
                if n==len(q):
                    counts[n]+=matched(xy,q)[0]['exact1']
            # 72 empty, 144 single and 288 pair images. Equal weight per category.
            if over<=1 and counts[0]>=71:
                candidates.append([4*counts[0]+2*counts[1]+counts[2],counts[2],counts[1],cut,extra])
        costs[name]=max(candidates)[-2:]
    return costs


def freeze(folder):
    file=folder/'cal_871001.jsonl.gz'
    old=json.loads((HERE/'dense_v11/results/lock.json').read_text())['code']
    assert all(sha(HERE/k)==v for k,v in old.items())
    names=['disk_camera.py','disk_run.py','disk_rule.py','dense_v12/protocol.md','refine_rescue.py',
           'dense_v11/results/lock.json','dense_v11/results/followup.json']
    return dict(code={**old,**{k:sha(HERE/k) for k in names}},
                calibration=sha(file),thresholds=CUTS,baselines=tune(records(file)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    args=p.parse_args()
    config=freeze(args.folder)
    with (args.folder/'lock.json').open('x') as f:
        json.dump(config,f,indent=2)
        print(file=f)
    print(config['baselines'])
