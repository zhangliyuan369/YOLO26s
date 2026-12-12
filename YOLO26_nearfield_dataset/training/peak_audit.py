"""Additional diagnostics on frozen heads: paired uncertainty, coordinate swap and v4 transfer."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluate_baseline import CONF, save_csv
from multi_peak_study import score_centers
from peak_evaluation import NAMES, checkpoints, load_split, measure, outputs, suppress
from peak_features import features
from ring_center_study import RING, source_truth
from source_families import SEEDS, STATES
from train_yolo26_baseline import DATA, write_json


def seed_summary(out):
    with (out/'probe.csv').open(encoding='utf-8') as f:
        totals = list(csv.DictReader(f))
    seeds = list(SEEDS['probe'])
    by_method = {}
    summary = []
    for name in NAMES:
        rows = [r for r in totals if r['method'] == name]
        mixed = [r for r in rows if r['state'] in ('CW','WC')]
        if len(rows) != 33*len(seeds) or len(mixed) != 8*len(seeds):
            raise ValueError('Incomplete probe rows')
        by_method[name] = np.array([np.mean([int(r['exact_1px']) for r in mixed if int(r['seed']) == s])
                                    for s in seeds])
        def count(frame, key='exact_1px'):
            return sum(int(r[key]) for r in frame)
        summary.append(dict(method=name, mix=count(mixed), mix3=count(mixed, 'exact_3px'),
                            equal=count([r for r in rows if r['state'] in ('CC','WW')]),
                            single=count([r for r in rows if r['state'].count('-') == 1]),
                            single_over=count([r for r in rows if r['state'].count('-') == 1], 'overcount'),
                            blank_fp=count([r for r in rows if r['state']=='--'], 'fp_3px'),
                            fp3=count(rows, 'fp_3px'), fp1=count(rows, 'fp_1px'),
                            **{f'mix_{g}':count([r for r in mixed if r['gap']==str(g)]) for g in (18,24,32,44)}))
    save_csv(out/'summary.csv', summary)
    rng = np.random.default_rng(2626)
    draws = rng.integers(0, len(seeds), size=(10000, len(seeds)))
    def average(mode):
        return np.mean([v for k, v in by_method.items() if k.split('_')[0] == mode], axis=0)
    comparison = {}
    for a, b in [('ordinary','relative'), ('paired','ordinary'), ('paired','shuffled'), ('paired','relative')]:
        diff = 100*(average(a)-average(b))
        interval = np.percentile(diff[draws].mean(axis=1), [2.5,97.5])
        comparison[f'{a}-{b}'] = dict(delta_pp=diff.mean(), percentile95=interval.tolist())
    write_json(out/'intervals.json', comparison)


def swap(cache, out, locked):
    """Post-hoc: hold the accepted peaks constant while changing the coordinate readout."""
    data = load_split(cache, 'probe', {'weights_sha256':locked['detector']})
    rel, linear = outputs(data, out, 'relative')
    rows = []
    for name in NAMES[4:]:
        prob, learned = outputs(data, out, name)
        for gate, scores in [('relative',rel), (name,prob)]:
            numbers = np.zeros(2, dtype=int)
            offset = 0
            for row, xy in zip(data['frames'],data['truths'],strict=True):
                sl = slice(offset, offset+row[4])
                offset += row[4]
                if row[3] not in (1,2):
                    continue
                keep = suppress(data['points'][sl,:2], scores[sl], [locked['choices'][gate]['threshold']])
                numbers += [measure(keep, pos[sl], xy, STATES[row[3]])[0,1] for pos in (linear,learned)]
            rows.append(dict(model=name, gate=gate, linear=numbers[0], learned=numbers[1]))
    save_csv(out/'swap.csv', rows)


def parents(evaluation, out, locked):
    meta = json.loads((evaluation/'summary.json').read_text(encoding='utf-8'))
    if meta['weights_sha256'] != locked['detector']:
        raise ValueError('Inconsistent v4 predictions')
    preds = json.loads((evaluation/'2048/predictions.json').read_text(encoding='utf-8'))
    images = sorted((DATA.parent/'images/val').glob('*.png'))
    if len(images) != 9 or set(preds) != {p.name for p in images}:
        raise ValueError('Inconsistent parent split')
    rows = []
    for image in images:
        with Image.open(image) as im:
            gray = np.asarray(im)
        boxes = [r['box'] for r in preds[image.name] if r['class'] == RING and r['score'] >= CONF]
        _, pts, x = features(gray, boxes)
        truth = np.array([item['xy'] for item in source_truth(image)]).reshape(-1,2)
        if any(np.linalg.norm(a-b)<=6 for i,a in enumerate(truth) for b in truth[:i]):
            raise ValueError('Non-unique acceptance region')
        for name in NAMES:
            score, pos = outputs(dict(points=pts, samples=x), out, name)
            keep = suppress(pts[:,:2], score, [locked['choices'][name]['threshold']])[:,0]
            rows.append(dict(parent=image.name, method=name, gt=len(truth), **score_centers(truth, pos[keep])))
    save_csv(out/'transfer.csv', rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--evaluation', type=Path, help='Optional evaluate_baseline.py folder for v4 transfer')
    args = p.parse_args()
    torch.set_num_threads(2)
    lock = json.loads((args.out/'locked.json').read_text())
    if lock['checkpoints'] != checkpoints(args.out):
        raise ValueError('Weights changed')
    seed_summary(args.out)
    swap(args.cache, args.out, lock)
    if args.evaluation:
        parents(args.evaluation, args.out, lock)
