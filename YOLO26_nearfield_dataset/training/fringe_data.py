"""New forward-model draws with paired backgrounds. Never reuse these as development images."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from joint_stress import render
from nearfield_data import scenes, textures
from pair_distance_study import camera

TEST = range(872000, 872032)
STRESS = range(873000, 873032)
MATCHED = range(874000, 874024)


def stress(seed):
    # Independent orientation of the pair relative to each edge. Unseen aspect ratio.
    rng = np.random.default_rng(seed)
    aspect = (1., 1.60)[(seed//4) % 2]
    z = rng.uniform(85, 132)
    radii = rng.uniform(34, 43, 2)
    theta = rng.uniform(0, np.pi, 2)
    angle = rng.uniform(0, 2*np.pi)
    vec = np.array([np.cos(angle), np.sin(angle)])
    axis = seed % 2
    edge = rng.uniform(56, 200, 2)
    margin = rng.uniform(3, 6) + 6*abs(vec[axis])
    edge[axis] = margin if seed % 4 < 2 else 256-margin
    yield 'empty', 0, 'none', [], np.ones((256, 256))
    for region, mid in [('interior', rng.uniform(46, 210, 2)), ('border', edge)]:
        for state, gap in [('C', 0), ('W', 0)] + [('CW', g) for g in (6, 8, 10, 12)]:
            ix = [0, 1] if gap else [int(state == 'W')]
            xy = mid + (np.array(ix)[:, None]-.5)*gap*vec
            signal = render(xy, radii[ix], state, theta[ix], z, aspect, samples=4)
            yield state, gap, region, xy.tolist(), signal


def balanced(seed):
    """Equal pre-camera contrast energy. The scaled single is a numerical control."""
    rng = np.random.default_rng(seed)
    mid = rng.uniform(64, 192, 2)
    r = rng.uniform(36, 42)
    z = rng.uniform(85, 132)
    a = rng.uniform(0, np.pi)
    vec = np.array([np.cos(a), np.sin(a)])
    theta = a + (seed % 2)*np.pi/2
    single = render([mid], [r], 'C', [theta], z, 1.6, samples=4).astype(float)-1
    for gap in (6, 8, 10, 12):
        xy = mid + np.array([[-.5], [.5]]) * gap * vec
        pair = render(xy, [r, r], 'WW', [0., 0.], z, 1., samples=4).astype(float)
        factor = np.linalg.norm(pair-1) / np.linalg.norm(single)
        scaled = 1 + single*factor
        assert scaled.min() > 0
        np.testing.assert_allclose(np.linalg.norm(scaled-1), np.linalg.norm(pair-1), rtol=1e-9)
        yield 'C', gap, 'interior', [mid.tolist()], scaled
        yield 'WW', gap, 'interior', xy.tolist(), pair


def build(out):
    out.mkdir(exist_ok=False, parents=True)
    for split, seeds in [('test', TEST), ('stress', STRESS), ('balanced', MATCHED)]:
        with (out/(split+'.jsonl')).open('x') as f:
            for seed in seeds:
                backgrounds, noise, _ = textures(seed)
                bg = backgrounds['fixed'][0]
                aspect = (1., 1.35 if split == 'test' else 1.60)[(seed//4) % 2]
                if split == 'stress':
                    rng = np.random.default_rng([seed, 77])
                    y, x = np.mgrid[:256, :256]
                    a, b = rng.uniform(-.23, .23, 2)
                    bg *= 1+.035*np.cos(.51*x+a*y+.0013*y*y)+.025*np.sin(.66*y+b*x-.001*x*x)
                    noise *= 1.45
                generator = dict(test=scenes, stress=stress, balanced=balanced)[split]
                for state, gap, region, xy, signal in generator(seed):
                    if split == 'balanced':
                        aspect = 1.6 if state == 'C' else 1.
                    if split == 'stress':
                        signal = cv2.GaussianBlur(signal, (0, 0), .70)
                    image = camera(signal, bg, noise)
                    key = f'{seed}_{region}_{state}_{gap}'
                    dest = out/(key+'.png')
                    Image.fromarray(image).save(dest, compress_level=3)
                    row = dict(seed=seed, key=key, state=state, gap=gap, region=region,
                               xy=xy, aspect=aspect, sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
                    print(json.dumps(row, separators=(',', ':')), file=f)
                print(split, seed, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    build(p.parse_args().folder)
