"""Trace weak-source losses and isolate the simulated scatterer cross term on matched scenes."""
import argparse
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from evaluate_baseline import CLASSES, CONF, save_csv
from multi_peak_study import propose, score_centers
from pair_distance_study import scene
from ring_center_study import RING, SEARCH, peak, responses


def candidates(model, gray, device):
    result = model.predict(np.repeat(gray[..., None], 3, axis=2), device=device, imgsz=len(gray),
                           rect=False, half=False, conf=.001, max_det=300, verbose=False)[0]
    return [box for *box, conf, cls in result.boxes.data.tolist() if CLASSES[int(cls)] == RING and conf >= CONF]


def in_box(p, regions):
    x, y = p
    return any(x1 <= x < x2 and y1 <= y < y2 for x1, y1, x2, y2 in regions)


def probe(radial, linear, boxes, fraction, xy, weak):
    # Predictions are frozen before any diagnostic uses ground truth.
    seeds = propose(radial, boxes, fraction)
    refined = [peak(linear, p, SEARCH//2, nearest=False)[1] for p in seeds]

    def near(points, center, tol):
        return int(any(np.linalg.norm(p-center) <= tol for p in points))

    y, x = np.where((radial > 0) & (radial == cv2.dilate(radial, np.ones((3, 3), np.uint8))))
    maxima = np.column_stack((x+.5, y+.5))
    local = maxima[np.linalg.norm(maxima-xy[weak], axis=1) <= 3]
    return dict(weak_in_box=int(in_box(xy[weak], boxes)), peak_3px=int(bool(len(local))),
                peak_in_box_3px=int(any(in_box(p, boxes) for p in local)), kept_3px=near(seeds, xy[weak], 3),
                weak_1px=near(refined, xy[weak], 1), strong_1px=near(refined, xy[1-weak], 1),
                **score_centers(xy, refined))


def run(weights, output, device):
    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = YOLO(str(weights))
    if model.names != dict(enumerate(CLASSES)):
        raise ValueError("Unexpected class order")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in range(26121300, 26121308):
        for gap, z, strength in product((18, 24, 32, 44), (80, 100, 120), ("CW", "WC")):
            normal, xy, _ = scene(seed, gap, strength, z)
            removed, xy2, _ = scene(seed, gap, strength, z, omit_cross=True)
            np.testing.assert_array_equal(xy, xy2)
            fixed = candidates(model, normal, device)
            for treatment, gray, boxes in (("full", normal, fixed), ("ablated_fixed", removed, fixed),
                                           ("ablated", removed, candidates(model, removed, device))):
                maps = dict(responses(gray.astype(np.float32)))
                for fraction in (1/3, .2):
                    stats = probe(maps["radial"], maps["radial_linear"], boxes, fraction, xy, strength.index("W"))
                    rows.append(dict(seed=seed, spacing_px=gap, z_mm=z, strength=strength, treatment=treatment,
                                     fraction=fraction, **stats))
        print(f"Group {seed} complete", flush=True)
    save_csv(output / "weak_ablation.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run(args.weights, args.output, args.device)
