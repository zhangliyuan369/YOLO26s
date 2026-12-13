"""Dense-v2 optical peak candidates. No source count, depth or label at inference."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import dense_detect
import dense_v2_data
from dense_localize import GRID, peaks, suppress
from ring_center_study import peak, responses
from train_yolo26_baseline import sha256

SIDE = 17
Y, X = np.mgrid[-8:9, -8:9]
ANNULUS = (X*X+Y*Y >= 25) & (X*X+Y*Y <= 64)


def extract(gray, boxes):
    """Same fusion field, 0.05 prefilter and 9 px suppression as dense-v1."""
    empty = np.empty((0, 6)), np.empty((0, 4, SIDE, SIDE), np.float32)
    if not len(boxes):
        return empty
    area = np.zeros(gray.shape, bool)
    for l, t, r, b, _ in boxes:
        area[max(0, int(t)):int(np.ceil(b)), max(0, int(l)):int(np.ceil(r))] = True
    if not area.any():
        return empty
    pixels = gray.astype(np.float32)
    maps = dict(responses(pixels))
    radial = maps['radial']
    bank = [maps['radial_z'+str(z)] for z in (80, 100, 120)]
    wave = np.mean([a/max(float(a[area].max()), 1e-8) for a in bank], axis=0)
    fused = np.sqrt(np.maximum(0, radial)*wave)
    x, y = peaks(fused)
    valid = area[y, x]
    x, y = x[valid], y[valid]
    strength = fused[y, x]
    ratio = strength / max(float(strength.max(initial=0)), 1e-8)
    points = suppress([[*peak(fused, (x[k]+.5, y[k]+.5), 0, False)[1], float(ratio[k])]
                       for k in np.flatnonzero(ratio >= min(GRID))])
    if not points:
        return empty
    # Use patches centered on the interpolated peak. Normalizers are fixed.
    stack = np.stack([pixels/32, radial/12000, maps['radial_linear']/3500, fused/100], axis=-1)
    padded = cv2.copyMakeBorder(stack, SIDE, SIDE, SIDE, SIDE, cv2.BORDER_REFLECT_101)
    patches, rows = [], []
    for u, v, s in points:
        patch = cv2.remap(padded, (X+u+SIDE-.5).astype('f'), (Y+v+SIDE-.5).astype('f'),
                          cv2.INTER_LINEAR)
        patch[:,:,0] -= np.mean(patch[:,:,0])
        bg = patch[ANNULUS, 3]
        level = np.median(bg)
        contrast = (patch[8,8,3]-level)/max(1.4826*np.median(abs(bg-level)), 1e-5)
        linear_xy = peak(maps['radial_linear'], (u,v), 5, False)[1]
        rows.append([u, v, s, float(contrast), *linear_xy])
        patches.append(patch.transpose(2,0,1))
    return np.array(rows), np.stack(patches)


def generate(data, boxes, split, v1, output):
    get_rows = dense_detect.read_split if v1 else dense_v2_data.read
    rows = get_rows(data, split)
    info = json.loads((boxes/'run.json').read_text())
    file = boxes/f'{split}.json'
    if info['data_sha256'] != sha256(data/'dataset.json') or info['outputs'][split] != sha256(file):
        raise ValueError('Mismatched detection cache')
    preds = json.loads(file.read_text())
    if set(preds) != {r['scene'] for r in rows}:
        raise ValueError('Incomplete cache')
    points, features, counts = [], [], []
    for i, row in enumerate(rows):
        p, f = extract(dense_detect.image(data,row), preds[row['scene']])
        points.append(p)
        features.append(f)
        counts.append(len(p))
        if i % 300 == 0:
            print(output.name, i, flush=True)
    with output.open('xb') as stream:
        np.savez(stream, points=np.concatenate(points), features=np.concatenate(features),
                 counts=counts, scenes=[r['scene'] for r in rows], detector=info['weights_sha256'],
                 algorithm=sha256(Path(__file__)), manifest=sha256(data/f'{split}.csv'),
                 predictions=sha256(file))
    print(output.name, len(rows), sum(counts), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('v1', 'v2', 'boxes', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    for sp in ('cal', 'eval'):
        generate(args.v1, Path(__file__).parent/'dense_v1/boxes', sp, True, args.out/f'fit_{sp}.npz')
    for sp in ('cal', 'eval'):
        generate(args.v2, args.boxes, sp, False, args.out/f'{sp}.npz')
