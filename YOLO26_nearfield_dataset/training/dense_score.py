"""Fit only on cal, lock thresholds, then score all dense-v1 evaluation frames."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from dense_detect import image, read_split
from dense_localize import FIXED, GRID, TUNED, localize
from evaluate_baseline import save_csv
from train_yolo26_baseline import sha256, write_json

BUDGET = .05


def measure(truth, predictions):
    # Distinct acceptance discs guarantee one-to-one counts at both tolerances.
    if len(truth) > 1:
        dist = np.linalg.norm(truth[:, None] - truth[None], axis=-1)
        if (dist[np.triu_indices(len(truth), 1)] <= 6).any():
            raise ValueError("Overlapping acceptance disks")
    n = len(predictions)
    pos = np.asarray(predictions).reshape(-1, 3)[:, :2]
    errors = np.linalg.norm(truth[:, None] - pos[None], axis=-1).min(axis=1, initial=np.inf)
    hits = int((errors <= 1).sum())
    near = int((errors <= 3).sum())
    return dict(outputs=n, hits1=hits, hits3=near, fp3=n-near,
                exact1=int(n == hits == len(truth)), exact3=int(n == near == len(truth)),
                over=int(n > len(truth)), errors=[float(e) if e <= 3 else None for e in errors])


def select(rows):
    valid = [r for r in rows if r['fp3'] <= BUDGET*r['frames']]
    if not valid:
        raise ValueError("No feasible operating point")
    return max(valid, key=lambda r: (r['exact1_multi'], r['exact3_multi'], -r['fp3'], r['threshold']))


def digest(data, boxes):
    return dict(manifest=sha256(data/'dataset.json'), run=sha256(boxes/'run.json'),
                algorithm=sha256(Path(__file__).with_name("dense_localize.py")),
                scorer=sha256(Path(__file__)), budget=BUDGET, grid=GRID)


def samples(data, boxes, split):
    run = json.loads((boxes/'run.json').read_text())
    file = boxes/f'{split}.json'
    if sha256(data/'dataset.json') != run['data_sha256'] or sha256(file) != run['outputs'][split]:
        raise ValueError("Cache provenance mismatch")
    preds = json.loads(file.read_text())
    rows = read_split(data, split)
    if set(preds) != {r['scene'] for r in rows}:
        raise ValueError("Missing or extra scenes in predictions")
    for i, r in enumerate(rows):
        points = localize(image(data, r), preds[r['scene']])
        xy = np.array([[float(r[f'x{k+1}']), float(r[f'y{k+1}'])]
                       for k in range(int(r['count']))]).reshape(-1, 2)
        if i % 200 == 0:
            print(split, i, '/', len(rows), flush=True)
        yield r, points, xy


def calibrate(data, boxes, out):
    out.mkdir(parents=True, exist_ok=False)
    rows = [dict(mode=m, threshold=t, frames=0, exact1_multi=0, exact3_multi=0, fp3=0)
            for m in TUNED for t in GRID]
    for _, points, xy in samples(data, boxes, 'cal'):
        for r in rows:
            pred = [p for p in points[r['mode']] if p[2] >= r['threshold']]
            result = measure(xy, pred)
            r['frames'] += 1
            r['fp3'] += result['fp3']
            if len(xy) >= 2:
                for k in ('exact1', 'exact3'):
                    r[k+'_multi'] += result[k]
    save_csv(out/'calibration.csv', rows)
    selected = {m: select([r for r in rows if r['mode'] == m])['threshold'] for m in TUNED}
    write_json(out/'lock.json', dict(inputs=digest(data, boxes), thresholds=selected,
               calibration=sha256(out/'calibration.csv'), numpy=np.__version__, opencv=cv2.__version__))
    print('Frozen thresholds', selected)


def aggregate(rows):
    def total(k):
        return sum(r[k] for r in rows)
    err = [e for r in rows for e in r['errors'] if e is not None]
    return dict(frames=len(rows), sources=total('count'), exact1=total('exact1'), exact3=total('exact3'),
                hits1=total('hits1'), hits3=total('hits3'), fp3=total('fp3'), over=total('over'),
                median3=float(np.median(err)) if err else None, p95_3=float(np.percentile(err, 95)) if err else None)


def evaluate(data, boxes, out):
    lock = json.loads((out/'lock.json').read_text())
    if lock['inputs'] != digest(data, boxes) or lock['calibration'] != sha256(out/'calibration.csv'):
        raise ValueError("Changed input, rules or calibration")
    with (out/'calibration.csv').open() as f:
        sweep = [{k: (v if k == "mode" else float(v)) for k, v in r.items()}
                 for r in csv.DictReader(f)]
    recomputed = {m: select([r for r in sweep if r["mode"] == m])["threshold"] for m in TUNED}
    if recomputed != lock['thresholds']:
        raise ValueError("Thresholds differ from calibration")
    if (out/'scores.csv').exists():
        raise FileExistsError("Keep previous results. Use a new folder.")
    rows = []
    for r, points, xy in samples(data, boxes, 'eval'):
        for m in FIXED + TUNED:
            pred = [p for p in points[m] if p[2] >= lock['thresholds'].get(m, 0)]
            rows.append(dict(scene=r['scene'], seed=int(r['seed']), state=r['state'], count=len(xy),
                         gap=int(r['gap_px']), z=int(r['z_mm']), noise=int(r['noise_scale']), mode=m,
                         **measure(xy, pred), centers=[[float(x),float(y)] for x,y,_ in pred]))
    groups = []
    for m in FIXED + TUNED:
        all_rows = [r for r in rows if r['mode'] == m]
        multi = [r for r in all_rows if r['count'] > 1]
        groups.extend([dict(mode=m, group=name, **aggregate(group))
                       for name,group in [('all',all_rows),('multi',multi)]])
        for field in ('count','gap','z','noise','state','seed'):
            subset = all_rows if field == 'count' else multi
            for k in sorted({r[field] for r in subset}):
                groups.append(dict(mode=m,group=f'{field}_{k}',
                                   **aggregate([r for r in subset if r[field]==k])))
    save_csv(out/'summary.csv',groups)
    for r in rows:
        for k in ('errors','centers'):
            r[k] = json.dumps(r[k], separators=(',', ':'))
    save_csv(out/'scores.csv',rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=['calibrate', 'evaluate'])
    for key in ("data","boxes","out"):
        p.add_argument("--"+key, required=True, type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    (calibrate if args.action == 'calibrate' else evaluate)(args.data,args.boxes,args.out)
