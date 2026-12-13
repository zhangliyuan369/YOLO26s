"""Recompute dense-v4 scores from archived positions with one-to-one assignment."""
import csv
import gzip
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from joint_audit import coords, matched

HERE = Path(__file__).resolve().parent
ROOT = HERE/'dense_v4'
RESULTS = ROOT/'results'
METHODS = {'v2','v3','amp_raw','amp_bg','imag_raw','magnitude','evidence','rescue'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def archive(root):
    lock = json.loads((root/'results/lock.json').read_text())
    with zipfile.ZipFile(root/'inputs.zip') as z:
        prefix = root.name.removeprefix('dense_')
        def read(name):
            return z.read(prefix+'-'+name)
        meta = read('data/dataset.json')
        run = read('boxes/run.json')
        assert digest(meta)==lock['inputs']['dataset.json']==json.loads(run)['data_sha256']
        assert digest(run)==lock['inputs']['run.json']
        seen, hashes = set(),set()
        for split in ('cal','eval'):
            rows = read(f'data/{split}.csv')
            boxes = read(f'boxes/{split}.json')
            assert digest(rows)==json.loads(meta)['splits'][split]
            assert digest(boxes)==json.loads(run)['outputs'][split]
            labels = list(csv.DictReader(rows.decode().splitlines()))
            assert len(set(r['sha256'] for r in labels)-hashes)==len(labels)
            hashes.update(r['sha256'] for r in labels)
            counts = Counter(r['seed'] for r in labels)
            assert not seen.intersection(counts)
            seen.update(counts)
            assert len(counts)==(12 if split=='cal' else 24)
            assert set(counts.values())=={103 if prefix=='v4' else 70}
            frames = {r['scene']:r for r in labels}
            assert len({s.casefold() for s in frames})==len(frames)
            detections = json.loads(boxes)
            assert len(frames)==len(labels) and set(frames)==set(detections)
            if prefix=='v4':
                pairs = defaultdict(list)
                for row in labels:
                    if int(row['count'])>=2:
                        key = (row['seed'],row['z_mm'],row['gap_px'],tuple(c.isupper() for c in row['state']))
                        pairs[key].append(row)
                assert len(pairs)==len(counts)*16
                for part in pairs.values():
                    assert len(part)==5 and {r['family'] for r in part}==set('ABPNH')
                    assert all(np.array_equal(coords(r),coords(part[0])) for r in part)
    return frames,detections


def verify_cutoffs():
    lock = json.loads((RESULTS/'lock.json').read_text())
    scan = (RESULTS/'calibration.csv').read_bytes()
    assert digest(scan)==lock['sweep']
    for path,v in lock['inputs'].items():
        if path not in ('run.json','dataset.json'):
            assert digest((HERE/path).read_bytes())==v, path
    for name,t in lock['thresholds'].items():
        rows = [{k:float(v) for k,v in r.items() if k!='method'}
                for r in csv.DictReader(scan.decode().splitlines()) if r['method']==name]
        feasible = [r for r in rows if r['fp3']<=.05*r['frames'] and r['fp_blank']==0]
        chosen = max(feasible,key=lambda r:(r['exact1_multi'],r['exact3_multi'],-r['fp3'],r['threshold']))
        assert t==chosen['threshold']


def summary(stats, errors, name):
    with (RESULTS/(name+'_summary.csv')).open() as f:
        rows = list(csv.DictReader(f))
    keys = set()
    for row in rows:
        key = row.get('method',name),row['group']
        assert key in stats and key not in keys
        keys.add(key)
        assert all(int(row[k])==v for k,v in stats[key].items()),key
        if errors[key]:
            np.testing.assert_allclose([float(row['median3']),float(row['p95_3'])],
                                       np.percentile(errors[key],[50,95]))
        else:
            assert not row['median3'] and not row['p95_3']
    assert keys==stats.keys()


def check(name):
    main = name=='eval'
    frames,boxes = archive(HERE/'dense_v3' if name=='history' else ROOT)
    stats,errors = defaultdict(Counter),defaultdict(list)
    seeds,seen = defaultdict(Counter),set()
    fails = Counter()
    with gzip.open(RESULTS/(name+'.jsonl.gz'),'rt') as f:
        for scene,positions in map(json.loads,f):
            assert scene not in seen
            seen.add(scene)
            row = frames[scene]
            xy = coords(row)
            n = len(xy)
            groups = ['all',f'count_{n}']
            if main:
                assert set(positions)==METHODS
                if positions['v2']:
                    assert positions['evidence']==positions['rescue']
                else:
                    assert not positions['evidence']
            else:
                positions = {name:positions}
            if n>=2:
                groups.append('multi')
                if main:
                    groups += ['family_'+row['family'],'gap_'+row['gap_px'],'noise_'+row['noise_scale'],
                               'seed_'+row['seed'],f'no_box_{int(not boxes[scene])}',
                               f"no_init_{int(not positions['v2'])}"]
            for m,pts in positions.items():
                c,_,err = matched(xy,pts)
                for g in groups:
                    stats[m,g].update(c)
                    errors[m,g].extend(err)
                if n>=2:
                    seeds[m][row['seed']] += c['exact1']
                    if m=='rescue' and not c['exact1']:
                        fails[row['family'],n,row['gap_px']] += 1
    assert seen==frames.keys()
    summary(stats,errors,name)
    print(name,len(seen)*len(seeds),'predictions',len(stats),'summaries')
    if main:
        print('Failures',fails)
    return seeds


def check_fft():
    def key(phase,row):
        return (str(phase),row['aspect'],row['seed'],row['state'],row['gap'],row['z_mm'])
    ref = {}
    for phase,name in enumerate(('fft_controls.csv','phase_only.csv')):
        with (HERE/'dense_v3/results'/name).open() as stream:
            for r in csv.DictReader(stream):
                if r['method']=='corrected':
                    ref[key(phase,r)] = r
    totals = defaultdict(Counter)
    with (RESULTS/'fft.csv').open() as stream:
        for row in csv.DictReader(stream):
            k = key(row['phase_only'],row)
            old = ref.pop(k)
            c,_,_ = matched(np.array(json.loads(old['truth'])),json.loads(row['positions']))
            assert all(int(row[j])==v for j,v in c.items() if j not in ('frames','sources'))
            assert int(row['outputs'])==c['hits3']+c['fp3']
            c['old'] = int(old['exact1'])
            totals[k[:2]].update(c)
    assert not ref and len(totals)==4
    for k,c in totals.items():
        assert c['frames']==96
        print('FFT (phase_only,aspect)',k,'v3',c['old'],'v4',c['exact1'],'FP3',c['fp3'])


def audit():
    verify_cutoffs()
    check_fft()
    results = check('eval')
    results.update(check('optical'))
    check('history')
    for m in ('v3','amp_bg','evidence','optical'):
        d = np.array([s-results[m][k] for k,s in sorted(results['rescue'].items())])/80
        assert len(d)==24
        boot = np.random.default_rng(613).choice(d,(10000,len(d))).mean(1)
        print('rescue vs',m,'pp',round(100*d.mean(),2),'wins',sum(d>0),'losses',sum(d<0),
              'paired bootstrap 95%',np.round(100*np.quantile(boot,[.025,.975]),2))


if __name__=='__main__':
    audit()
