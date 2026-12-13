"""Rebuild dense-v1 grayscale scenes and subpixel source labels without a checkpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from evaluate_baseline import save_csv
from pair_distance_study import SIZE, camera, noise_draws, perturbation
from train_yolo26_baseline import sha256, write_json

SEEDS = {"cal": range(313000, 313012), "eval": range(314000, 314024)}
GAPS = (14, 20, 32)
DEPTHS = (80, 100, 120)
STATES = ("CC", "CW", "WC", "WW", "CWC", "WCW")
SAMPLES = 4


def layout(seed):
    rng = np.random.default_rng(seed)
    origin = rng.uniform(88, 168, 2)
    angle = rng.uniform(0, 2*np.pi) + np.array([0., np.pi/3])
    offsets = np.vstack(([0., 0.], np.column_stack((np.cos(angle), np.sin(angle)))))
    radii = rng.uniform(45, 75, 3)
    bg, noise = noise_draws(rng)
    scale = 1 if seed % 2 == 0 else 2
    return origin, offsets, radii, bg, noise * scale, scale


def design(seed):
    yield 0, 0, "empty"
    for z in DEPTHS:
        for single in ("C", "W"):
            yield z, 0, single
        for gap in GAPS:
            for state in STATES:
                yield z, gap, state


def scene_id(seed, z, gap, state):
    # Keep strength pairs (e.g. aAa and aaa) distinct on case-insensitive volumes.
    tag = "weak_" + state if state!="empty" and state.islower() else state
    return f"{seed}_{z}_{gap}_{tag}"


def generate(directory, split, seed, *, geometry=layout, cases=design):
    origin, offsets, radii, bg, noise, scale = geometry(seed)
    axis = (np.arange(SIZE*SAMPLES)+.5)/SAMPLES
    cache, records = {}, []
    previous = last_gap = None
    for z, gap, state in cases(seed):
        if z != previous:
            cache.clear()
        elif gap != last_gap:
            cache = {k: v for k, v in cache.items() if k[0] == 0}
        previous, last_gap = z, gap
        xy = origin + gap*offsets
        n = 0 if state == "empty" else len(state)
        if n:
            field = np.ones((len(axis), len(axis)), dtype=np.complex128)
            for i, symbol in enumerate(state):
                # The first source does not move as spacing changes.
                key = (i, symbol, gap if i else 0)
                if key not in cache:
                    cache[key] = perturbation(axis, xy[i], radii[i], symbol, z)
                field += cache[key]
            intensity = (abs(field)**2).reshape(SIZE, SAMPLES, SIZE, SAMPLES).mean((1, 3))
        else:
            intensity = np.ones((SIZE, SIZE))
        image = camera(intensity, bg, noise)
        name = scene_id(seed, z, gap, state)
        path = directory / (name + ".png")
        Image.fromarray(image).save(path, compress_level=3)
        row = dict(scene=name, split=split, seed=seed, z_mm=z, gap_px=gap, state=state,
                   noise_scale=scale, count=n, sha256=sha256(path))
        for i in range(len(xy)):
            for label, v in zip(("x", "y", "radius_um"), (*xy[i], radii[i])):
                row[f"{label}{i+1}"] = float(v) if i < n else ""
        records.append(row)
    return records


def build(out, workers, *, seeds_by_split=SEEDS, geometry=layout, version="dense-v1", cases=design):
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    for split, seeds in seeds_by_split.items():
        folder = out/split
        folder.mkdir()
        rows = []
        with ThreadPoolExecutor(workers) as pool:
            for records in pool.map(lambda seed: generate(folder, split, seed, geometry=geometry, cases=cases), seeds):
                rows.extend(records)
                print(split, len(rows), flush=True)
        save_csv(out/f"{split}.csv", rows)
    write_json(out/"dataset.json", dict(version=version, samples_per_axis=SAMPLES,
               splits={k: sha256(out/f"{k}.csv") for k in seeds_by_split}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    build(args.out, args.workers)
