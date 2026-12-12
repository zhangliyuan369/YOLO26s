"""Freeze candidate locations and extract patch features independently of model selection."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ring_center_study import SEARCH, peak, responses
from source_families import GAPS, STATES, groups

RADIUS = 6
SIDE = 2*RADIUS+1
DIM = SIDE*SIDE*3
yy, xx = np.mgrid[-10:11, -10:11]
AY, AX = np.where((xx**2+yy**2 >= 25) & (xx**2+yy**2 <= 100))
AY, AX = AY-10, AX-10


def patches(maps, ij):
    padded = np.pad(maps, ((0, 0), (RADIUS, RADIUS), (RADIUS, RADIUS)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (SIDE, SIDE), axis=(1, 2))
    return windows[:, ij[:, 1], ij[:, 0]].transpose(1, 0, 2, 3).reshape(len(ij), DIM)


def features(gray, boxes):
    """Return candidates in descending raw peak order, their scores, and feature images.

    Pixel centers are at i+0.5. Input arguments contain no scene metadata or labels.
    """
    pixels = gray.astype(np.float32)
    maps = dict(responses(pixels))
    radial, linear = maps['radial'], maps['radial_linear']
    images = np.stack(((pixels-142)/25, radial/12000, linear/3500))
    y, x = np.where((radial > 0) & (radial == cv2.dilate(radial, np.ones((3, 3), np.uint8))))
    val = radial[y, x]
    ratio = np.zeros_like(val)
    for x1, y1, x2, y2 in boxes:
        ok = (x+.5 >= x1) & (x+.5 < x2) & (y+.5 >= y1) & (y+.5 < y2)
        if ok.any():
            ratio[ok] = np.maximum(ratio[ok], val[ok]/val[ok].max())
    eligible = np.flatnonzero((ratio > 0) & (x > 0) & (y > 0) &
                              (x < gray.shape[1]-1) & (y < gray.shape[0]-1))
    idx = eligible[np.argsort(-val[eligible], kind="stable")]
    ij = np.column_stack((x[idx], y[idx]))
    if not len(idx):
        return images, np.empty((0, 6)), np.empty((0, DIM), np.float32)
    padded = np.pad(radial, 10, mode='reflect')
    ring = padded[10+y[idx, None]+AY, 10+x[idx, None]+AX]
    med = np.median(ring, axis=1)
    mad = np.median(np.abs(ring-med[:, None]), axis=1)
    contrast = (val[idx]-med)/np.maximum(1.4826*mad, 1e-5)
    sub = [peak(radial, p, 0, nearest=True)[1] for p in ij+.5]
    refined = [peak(linear, p, SEARCH//2, nearest=False)[1] for p in sub]
    candidates = np.column_stack((ij+.5, refined, ratio[idx], contrast))
    return images, candidates, patches(images, ij)


def build(cache, split):
    directory = cache/split
    meta = json.loads((directory/'complete.json').read_text())
    weights = meta['weights_sha256']
    frames, truths, points, data, samples, labels, anchors = [], [], [], [], [], [], []
    rng = np.random.default_rng(62341)
    for k, (seed, gap, z) in enumerate(groups(split)):
        with np.load(directory/f'{seed}_{gap}_{z}.npz') as f:
            if f['weights'].item() != weights:
                raise ValueError('Mixed detector cache')
            xy = f['xy']
            # Training only: jitter each anchor identically in all nine views.
            if split == 'train':
                ij = np.floor(xy).astype(int) + rng.integers(-1, 2, size=(2, 2))
                anchor_set = []
            for state, gray in zip(STATES, f['images'], strict=True):
                if split != 'train' and state == '--' and gap != GAPS[0]:
                    continue  # one empty image per seed, no duplicate scoring
                maps, points_i, vectors = features(gray, f[state])
                present = np.array([s != '-' for s in state])
                if split == 'train':
                    anchor_set.append(np.column_stack((patches(maps, ij), present, xy-ij-.5)))
                    if len(vectors):
                        # Use all actual candidate samples as well, including non-source peaks.
                        delta = xy[None, :, :] - points_i[:, None, :2]
                        distance = np.linalg.norm(delta, axis=2)
                        distance[:, ~present] = np.inf
                        labels.append(np.column_stack((distance.min(1) <= 3,
                                      delta[np.arange(len(delta)), distance.argmin(1)])))
                        samples.append(vectors)
                else:
                    points.append(points_i)
                    data.append(vectors)
                    frames.append([seed, gap, z, STATES.index(state), len(vectors)])
                    truths.append(xy)
            if split == 'train':
                anchors.append(anchor_set)
        if k % 40 == 39:
            print(split, k+1, "groups", flush=True)
    if split == 'train':
        arrays = dict(samples=np.concatenate(samples), labels=np.concatenate(labels).astype('f'),
                      anchors=np.asarray(anchors, dtype='f'))
    else:
        arrays = dict(samples=np.concatenate(data), points=np.concatenate(points),
                      frames=np.asarray(frames), truths=np.asarray(truths))
    np.savez(cache/f'{split}.npz', weights=weights, **arrays)
    print(split, {key: value.shape for key, value in arrays.items()}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--splits', nargs='+', choices=('train', 'cal', 'probe'), default=['train','cal','probe'])
    args = p.parse_args()
    cv2.setNumThreads(1)
    for split in args.splits:
        build(args.cache, split)
