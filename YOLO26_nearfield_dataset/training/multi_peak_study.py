"""Can one ring proposal contain multiple independent sources? Paired deletion controls."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from evaluate_baseline import CLASSES, CONF, save_csv
from pair_distance_study import scene
from ring_center_study import RING, SEARCH, center, peak, responses
from train_yolo26_baseline import sha256, write_json


def propose(score, regions, fraction=1/3):
    """All strong radial maxima in each region; no prior on the number of sources."""
    h, w = score.shape
    maxima = cv2.dilate(score, np.ones((3, 3), np.uint8)) == score
    y, x = np.where(maxima & (score > 0))
    v = score[y, x]
    selected = np.zeros(len(y), dtype=bool)
    for x1, y1, x2, y2 in regions:
        inside = (x+.5 >= x1) & (y+.5 >= y1) & (x+.5 < x2) & (y+.5 < y2)
        if inside.any():
            selected |= inside & (v >= v[inside].max()*fraction)
    selected &= (x > 0) & (x < w-1) & (y > 0) & (y < h-1)
    chosen = []
    for k in np.flatnonzero(selected)[np.argsort(-v[selected])]:
        xy = np.array([x[k]+.5, y[k]+.5])
        if all(np.linalg.norm(xy - prev) >= SEARCH for prev in chosen):
            chosen.append(xy)
    return [peak(score, xy, 0, nearest=True)[1] for xy in chosen]


def estimate(gray, detections):
    """Do not pass in source positions, number of sources, or propagation distance."""
    variants = {f"boxes_{threshold}": [center(box) for box, conf in detections if conf >= threshold]
                for threshold in (0.001, 0.05, CONF)}
    regions = [box for box, conf in detections if conf >= CONF]
    for mode, score in responses(gray.astype(np.float32)):
        if mode == "radial":
            variants["gradient_global"] = propose(score, [[0, 0, gray.shape[1], gray.shape[0]]])
            variants["gradient_gated"] = propose(score, regions)
        if mode in ("radial_linear", "radial_z100"):
            for kind in ("global", "gated"):
                variants[f"{mode}_{kind}"] = [peak(score, xy, SEARCH//2, nearest=False)[1]
                                              for xy in variants[f"gradient_{kind}"]]
    return variants


def score_centers(xy, points):
    # Source spacings exceed 2 * 3 px, so no detection can match more than one source.
    distance = np.linalg.norm(xy[:, None, :] - np.asarray(points).reshape(-1, 2), axis=-1)
    best = distance.min(axis=1, initial=np.inf)
    stats = {"count": len(points), "overcount": int(len(points) > len(xy))}
    for tol in (1, 2, 3):
        tp = int((best <= tol).sum())
        stats[f"all_{tol}px"] = int(tp == len(xy))
        stats[f"exact_{tol}px"] = int(tp == len(xy) == len(points))
        stats[f"fp_{tol}px"] = len(points) - tp
    return stats


def run(weights, output, device):
    if not weights.is_file():
        raise FileNotFoundError(weights)
    output.mkdir(parents=True, exist_ok=False)
    model = YOLO(str(weights))
    if model.names != dict(enumerate(CLASSES)):
        raise ValueError("Unexpected class order")
    rows = []
    design = product((18, 24, 32, 44), ("CC", "CW", "WW"), range(4))
    for index, (spacing, strength, rep) in enumerate(design):
        seed = 26121200 + index
        for distance in (80, 100, 120):
            for single in (None, rep % 2):
                gray, xy, _ = scene(seed, spacing, strength, distance, single=single)
                result = model.predict(np.repeat(gray[..., None], 3, axis=2), device=device, imgsz=len(gray),
                                       rect=False, half=False, conf=.001, max_det=300, verbose=False)[0]
                detections = [(box, conf) for *box, conf, c in result.boxes.data.tolist() if CLASSES[int(c)] == RING]
                for mode, points in estimate(gray, detections).items():
                    rows.append(dict(seed=seed, spacing_px=spacing, strength=strength, z_mm=distance,
                                     sources=len(xy), mode=mode, **score_centers(xy, points)))
        if (index+1) % 8 == 0:
            print(f"{index+1}/48 groups", flush=True)
    save_csv(output / "multiplicity.csv", rows)
    results = {}
    for n in (1, 2):
        results[n] = {}
        for mode in sorted({r["mode"] for r in rows}):
            group = [r for r in rows if r["sources"] == n and r["mode"] == mode]
            results[n][mode] = {key: sum(r[key] for r in group) for key in list(group[0])[6:]}
    write_json(output / "multiplicity.json", {"weights_sha256": sha256(weights), "results": results})


def check_parents(evaluation, output):
    """Recheck point precision on the original full images, including the blank and spot-only cases."""
    import json
    from PIL import Image
    from ring_center_study import source_truth
    from train_yolo26_baseline import DATA

    preds = json.loads((evaluation / "2048/predictions.json").read_text(encoding="utf-8"))
    images = sorted((DATA.parent / "images" / "val").glob("*.png"))
    if len(images) != 9 or {p.name for p in images} != set(preds):
        raise ValueError("Unexpected set of validation parents")
    rows = []
    for path in images:
        with Image.open(path) as im:
            gray = np.asarray(im)
        boxes = [(p["box"], p["score"]) for p in preds[path.name] if p["class"] == RING]
        variants = estimate(gray, boxes)
        truth = np.array([t["xy"] for t in source_truth(path)]).reshape(-1, 2)
        for i, a in enumerate(truth):
            if any(np.linalg.norm(b - a) <= 6 for b in truth[:i]):
                raise ValueError("Acceptance disks are not disjoint")
        for mode, points in variants.items():
            rows.append(dict(image=path.name, rings=len(truth), mode=mode, **score_centers(truth, points)))
    save_csv(output / "parent_points.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--evaluation", type=Path, help="Also analyze this evaluate_baseline.py result")
    args = parser.parse_args()
    run(args.weights, args.output, args.device)
    if args.evaluation:
        check_parents(args.evaluation, args.output)
