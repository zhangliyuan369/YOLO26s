"""Matched source-strength intervention on new seeds. Vary the two screens, not the nuisance draws."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from evaluate_baseline import CLASSES, save_csv
from multi_peak_study import estimate, score_centers
from pair_distance_study import scene
from ring_center_study import RING
from train_yolo26_baseline import sha256, write_json


def run(weights, output, device):
    if not weights.is_file():
        raise FileNotFoundError(weights)
    output.mkdir(parents=True, exist_ok=False)
    model = YOLO(str(weights))
    if model.names != dict(enumerate(CLASSES)):
        raise ValueError("Unexpected class order")
    rows = []
    for seed in range(26121300, 26121308):
        for spacing, z, strength in product((18, 24, 32, 44), (80, 100, 120), ("CC", "CW", "WC", "WW")):
            gray, xy, radii = scene(seed, spacing, strength, z)
            result = model.predict(np.repeat(gray[..., None], 3, axis=2), device=device, imgsz=len(gray),
                                   rect=False, half=False, conf=.001, max_det=300, verbose=False)[0]
            detections = [(box, conf) for *box, conf, c in result.boxes.data.tolist() if CLASSES[int(c)] == RING]
            for mode, points in estimate(gray, detections).items():
                dist = np.linalg.norm(xy[:, None] - np.asarray(points).reshape(-1, 2), axis=-1)
                best = dist.min(axis=1, initial=np.inf)
                rows.append(dict(seed=seed, spacing_px=spacing, z_mm=z, strength=strength, mode=mode,
                                 radius_a_um=radii[0], radius_b_um=radii[1],
                                 a_within_3px=int(best[0] <= 3), b_within_3px=int(best[1] <= 3),
                                 **score_centers(xy, points)))
        print(f"Group {seed} complete", flush=True)
    save_csv(output / "matched_strength.csv", rows)
    write_json(output / "matched_run.json", {"weights_sha256": sha256(weights), "independent_seeds": 8,
               "repeated_conditions_per_seed": 48, "images": 384, "device": device})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run(args.weights, args.output, args.device)
