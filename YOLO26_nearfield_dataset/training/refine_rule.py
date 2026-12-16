"""Freeze decision rules with calibration scenes only. No test labels used for thresholds."""
from pathlib import Path
import json
from tangent_rule import choose, sha, records, HERE

ROOT = HERE/'dense_v11'
NETS = (871001,871002,871003)
ORIGINAL = json.loads((HERE/'dense_v9/results/lock.json').read_text())['thresholds']['projected']
RULES = {
    'v10':('projected','constant'), 'adaptive_only':('projected','adaptive'),
    'recal':('projected','adaptive'), 'raw_after':('late_raw','adaptive'),
    'early':('early','adaptive'), 'late':('late','adaptive'),
    'fixed':('fixed','constant'), 'plane':('late_plane','adaptive'),
    'cnn':('late_cnn','adaptive'), 'gain':('gain','adaptive'),
    'same_early':('early','adaptive'), 'same_late':('late','adaptive'),
}


def value(p,key):
    if key=='gain':
        return p['double'][0]-p['single'][0]
    return p[key]


def eligible(p):
    s,d = p['single'],p['double']
    return bool(s and d and (s[0]>.06 or d[0]>.12))


def calibrate(rows):
    assert {r['seed'] for r in rows}==set(range(920000,920016))
    singles = [r['pred'] for r in rows if len(r['xy'])==1]
    assert len(singles)==256
    valid = [p for p in singles if eligible(p)]
    out = {}
    for method,(key,_) in RULES.items():
        if method in ('v10','adaptive_only'):
            cut = ORIGINAL
        elif method.startswith('same_'):
            cut = sorted(max(p['early'],p['late']) for p in valid)[-2]
        else:
            cut = sorted(value(p,key) for p in valid)[-2]
        out[method] = cut
    return out


def decision(p,method,cuts):
    key,coords = RULES[method]
    if eligible(p):
        double = value(p,key)>cuts[method]
        return p[coords] if double else p['single'][1]
    chosen = choose(p,'projected',{'projected':ORIGINAL})
    return p[coords] if len(chosen)==2 else chosen


def lock(folder):
    old=json.loads((HERE/'dense_v10/lock.json').read_text())
    assert all(sha(HERE/k)==v for k,v in old.items())
    names=['refine_data.py','refine_first.py','refine_rule.py','dense_v11/protocol.md','dense_v10/lock.json']
    code={**old,**{f:sha(HERE/f) for f in names}}
    cuts={}
    for net in NETS:
        path=folder/'cal'/f'{net}.jsonl.gz'
        cuts[str(net)]=dict(sha=sha(path),cuts=calibrate(records(path)))
    return dict(code=code,calibration=cuts)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    args=p.parse_args()
    config=lock(args.results)
    with (args.results/'lock.json').open('x') as f:
        json.dump(config,f,indent=2)
        print(file=f)
