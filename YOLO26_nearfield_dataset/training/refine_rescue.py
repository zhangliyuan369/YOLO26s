"""Follow-up only. Preserve every accepted V10 pair, reconsider rejected doubles."""
import argparse
from pathlib import Path
import json

from refine_rule import ROOT,NETS,ORIGINAL,eligible
from refine_data import SPLITS,build
from tangent_rule import HERE,records,sha,choose

FRESH = range(923000,923040)
FEATURES = ('gain','after','before_gain','after_gain','raw_gain','joint','early_joint')
METHODS = ('v10',*FEATURES,'joint_fixed')


def evidence(p):
    gain = max(0.,p['double'][0]-p['single'][0])
    early,late,raw,old = [max(0.,p[k]) for k in ('early','late','late_raw','projected')]
    return dict(gain=gain,after=late,before_gain=early*gain,after_gain=late*gain,
                raw_gain=raw*gain,joint=late*raw*gain,early_joint=early*old*gain)


def rejected(p):
    return eligible(p) and p['projected']<=ORIGINAL


def rescue(p,method,cuts):
    old = choose(p,'projected',{'projected':ORIGINAL})
    if len(old)==2:
        return p['constant']
    if method=='v10' or not rejected(p):
        return old
    metric = 'joint' if method=='joint_fixed' else method
    if evidence(p)[metric]>cuts[metric]:
        return p['constant' if method=='joint_fixed' else 'adaptive']
    return old


def freeze(folder):
    scores=[]
    archive={}
    for split in ['cal','test']:
        for net in NETS:
            path=folder/split/f'{net}.jsonl.gz'
            rows=records(path)
            assert set(r['seed'] for r in rows)==set(SPLITS[split])
            assert sum(len(r['xy'])==1 for r in rows)==16*len(SPLITS[split])
            scores.extend(evidence(r['pred']) for r in rows
                          if len(r['xy'])==1 and rejected(r['pred']))
            archive[f'{split}/{net}']=sha(path)
    cuts={k:sorted(s[k] for s in scores)[-7] for k in FEATURES}
    files=['refine_rescue.py','dense_v11/followup.md','dense_v11/results/lock.json']
    return dict(cuts=cuts,development=archive,code={p:sha(HERE/p) for p in files})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['build','freeze'])
    p.add_argument('folder',type=Path)
    args=p.parse_args()
    if args.action=='build':
        SPLITS['validation']=FRESH
        build('validation',args.folder,5)
    else:
        config=freeze(args.folder)
        with (args.folder/'followup.json').open('x') as f:
            json.dump(config,f,indent=2)
            print(file=f)
