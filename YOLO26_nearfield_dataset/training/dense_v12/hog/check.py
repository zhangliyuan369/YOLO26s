"""Verify archived decisions and independently match centers if full work files are present."""
from pathlib import Path
import csv, gzip, json, sys
from math import hypot
from collections import Counter
root=Path(__file__).resolve().parent/'results'
if len(sys.argv)>2:root=Path(sys.argv[2])
with gzip.open(root/'scores.csv.gz','rt') as f:
    data=list(csv.DictReader(f))
assert len(data)==4608 and len(set(r['pixels'] for r in data))==4608
assert all(len({x[k] for x in data if x['seed']==s})==1 for k in ['split'] for s in set(x['seed'] for x in data))
cal=[x for x in data if x['split']=='cal']
assert len(cal)==576 and all(x['state'] in {'C','W'} for x in cal)
with (root/'results.csv').open() as f:results=list(csv.DictReader(f))
assert len(results)==42
for row in results:
    m=row['method']
    t=float(row['threshold'])
    keep=lambda x:bool(x[m]) and float(x[m])>t
    assert sum(map(keep,cal))==int(row['allowed'])
    test=[x for x in data if x['split']==row['split'] and keep(x)]
    cc=Counter(x['state'] for x in test)
    assert cc['CW']==int(row['two_of_1152'])
    assert cc['W']+cc['C']==int(row['split_of_576'])
    assert cc['empty']==int(row['two_on_empty_288'])
    assert sum(int(x['within1']) for x in test)==int(row['both1'])
    assert int(row['both1'])+int(row['over1'])==cc['CW']
if len(sys.argv)>1:
    path=Path(sys.argv[1])
    lut={r['pixels']:r for r in data}
    matched=0
    for name in ['fit','cal','C','P']:
        with gzip.open(path/(name+'.jsonl.gz'),'rt') as f:
            for record in map(json.loads,f):
                if name=='fit':
                    assert record['pixels'] not in lut
                    continue
                s=lut[record['pixels']]
                assert s['split']==name
                matched+=1
                true=record['xy']
                guess=record['pred']['double']
                def close(p,q):return hypot(p[0]-q[0],p[1]-q[1])<=1
                ok=bool(len(true)==2 and guess and any(
                    close(true[0],guess[1][i]) and close(true[1],guess[1][1-i]) for i in [0,1]))
                assert ok==bool(int(s['within1']))
    assert matched==len(lut)
print('Verified 4608 evaluation/calibration records and 42 operating points.')
