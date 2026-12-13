"""Localization without source labels, propagation distance or source count."""
import cv2
import numpy as np

from ring_center_study import SEARCH, peak, responses

FIXED = ("box", "chirp100_near", "chirp80_free")
TUNED = ("radial", "radial_linear", "fusion")
GRID = [i/100 for i in range(5, 96, 5)] + [1.01]
RADIUS = 9


def peaks(score):
    y, x = np.where((score == cv2.dilate(score, np.ones((3, 3), np.uint8))) & (score > 0))
    ok = (x > 0) & (y > 0) & (x < score.shape[1]-1) & (y < score.shape[0]-1)
    return x[ok], y[ok]


def assign(score, boxes, free):
    """Nearest eligible peak, or strongest unclaimed peak per box in confidence order."""
    used, result = set(), []
    x, y = peaks(score)
    for x1, y1, x2, y2, conf in boxes:
        xy = np.array([x1+x2, y1+y2])/2
        dist = (x+.5-xy[0])**2 + (y+.5-xy[1])**2
        ids = np.flatnonzero(dist <= SEARCH**2)
        if not len(ids):
            result.append([*xy, conf])
            continue
        values = score[y[ids], x[ids]]
        ids = ids[values >= values.max()/3]
        order = -score[y[ids], x[ids]] if free else dist[ids]
        for k in ids[np.argsort(order, kind="stable")]:
            if k not in used:
                used.add(k)
                _, sub = peak(score, (x[k]+.5, y[k]+.5), 0, False)
                result.append([*sub, conf])
                break
            if not free:
                break
    return result


def suppress(entries):
    kept = []
    for x, y, score in sorted(entries, key=lambda e: -e[2]):
        if all((x-a)**2+(y-b)**2 >= RADIUS**2 for a, b, _ in kept):
            kept.append([x, y, score])
    return kept


def localize(gray, boxes):
    out = {key: [] for key in FIXED + TUNED}
    if not boxes:
        return out
    boxes = sorted(boxes, key=lambda b: -b[4])
    out['box'] = [[(l+r)/2, (t+b)/2, c] for l, t, r, b, c in boxes]
    maps = dict(responses(gray.astype(np.float32)))
    out['chirp100_near'] = assign(maps['radial_z100'], boxes, False)
    out['chirp80_free'] = assign(maps['radial_z80'], boxes, True)
    radial, linear = maps['radial'], maps['radial_linear']
    # A merged box can contribute multiple distinct sources. No truth-based crop.
    region = np.zeros(gray.shape, bool)
    for l, t, r, b, _ in boxes:
        region[max(0, int(t)):int(np.ceil(b)), max(0, int(l)):int(np.ceil(r))] = True
    if not region.any():
        return out
    bank = [maps['radial_z'+str(z)] for z in (80, 100, 120)]
    wave = np.mean([a/max(float(a[region].max()), 1e-8) for a in bank], axis=0)
    fused = np.sqrt(np.maximum(0, radial) * wave)
    for mode, surface in [('radial', radial), ('fusion', fused)]:
        x, y = peaks(surface)
        mask = region[y, x]
        x, y = x[mask], y[mask]
        strength = surface[y, x]
        ratio = strength/max(float(strength.max(initial=0)), 1e-8)
        candidates, adjusted = [], []
        for i in np.flatnonzero(ratio >= min(GRID)):
            xy = peak(surface, (x[i]+.5, y[i]+.5), 0, False)[1]
            candidates.append([*xy, float(ratio[i])])
            if mode == 'radial':
                pos = peak(linear, xy, 5, False)[1]
                adjusted.append([*pos, float(ratio[i])])
        out[mode] = suppress(candidates)
        if mode == 'radial':
            out['radial_linear'] = suppress(adjusted)
    return out
