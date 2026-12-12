"""Render balanced matched families, then cache a frozen detector's proposals.

Every group has one seed, one spacing, and one distance. No truth is used by the
detector. The same empty frame is cached at every spacing but evaluated only once per seed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from evaluate_baseline import CLASSES, CONF
from pair_distance_study import SIZE, camera, geometry, noise_draws, perturbation
from ring_center_study import RING
from train_yolo26_baseline import sha256, write_json

SEEDS = {"train": range(270000, 270080), "cal": range(271000, 271024), "probe": range(272000, 272048)}
GAPS = (18, 24, 32, 44)
DEPTHS = (80, 100, 120)
STATES = ("CC", "CW", "WC", "WW", "C-", "W-", "-C", "-W", "--")


def groups(split):
    for i, seed in enumerate(SEEDS[split]):
        for j, gap in enumerate(GAPS):
            yield seed, gap, DEPTHS[(i+j) % len(DEPTHS)]


def render(seed, gap, z, samples=4):
    rng, xy, radii = geometry(seed, gap)
    axis = (np.arange(SIZE*samples)+.5) / samples
    fields = {(i, s): perturbation(axis, xy[i], radii[i], s, z)
              for i in (0, 1) for s in ("C", "W")}
    draws = noise_draws(rng)
    images = []
    for a, b in STATES:
        if a == b == "-":
            intensity = np.ones((SIZE, SIZE))
        else:
            signal = abs(1 + fields.get((0, a), 0) + fields.get((1, b), 0))**2
            intensity = signal.reshape(SIZE, samples, SIZE, samples).mean(axis=(1, 3))
        images.append(camera(intensity, *draws))
    return np.stack(images), xy, radii


def proposals(model, images, device):
    rgb = [np.repeat(im[..., None], 3, axis=2) for im in images]
    results = model.predict(rgb, imgsz=SIZE, device=device, half=False, rect=False,
                            conf=.001, max_det=300, verbose=False)
    return [np.array([box for *box, conf, cls in result.boxes.data.tolist()
                      if CLASSES[int(cls)] == RING and conf >= CONF], dtype=np.float32).reshape(-1, 4)
            for result in results]


def build(weights, out, splits, device, workers):
    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = YOLO(str(weights))
    if model.names != dict(enumerate(CLASSES)):
        raise ValueError("Wrong model class order")
    out.mkdir(exist_ok=True, parents=True)
    for split in splits:
        directory = out / split
        directory.mkdir(exist_ok=True)
        tasks = list(groups(split))
        fingerprint = sha256(weights)
        def run(task):
            seed, gap, z = task
            path = directory / f"{seed}_{gap}_{z}.npz"
            if path.exists():
                with np.load(path) as f:
                    if f['weights'].item() != fingerprint:
                        raise ValueError("Existing cache uses different weights")
                return None
            return path, render(seed, gap, z)
        # Limit the number of in-flight renders, including on older Python versions.
        with ThreadPoolExecutor(workers) as pool:
            for start in range(0, len(tasks), 8):
                for item in pool.map(run, tasks[start:start+8]):
                    if item is None:
                        continue
                    path, (images, xy, radii) = item
                    boxes = proposals(model, images, device)
                    tmp = path.with_suffix(".tmp.npz")
                    np.savez(tmp, images=images, xy=xy, radii=radii, weights=fingerprint,
                             **{s: b for s, b in zip(STATES, boxes, strict=True)})
                    tmp.replace(path)
                print(split, min(start+8, len(tasks)), "/", len(tasks), flush=True)
        write_json(directory/"complete.json", {"weights_sha256": fingerprint, "device": device,
                   "groups": len(tasks), "seeds": list(SEEDS[split]), "states": STATES})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--splits", nargs="+", choices=list(SEEDS), default=list(SEEDS))
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(3)
    build(args.weights, args.cache, args.splits, args.device, args.workers)
