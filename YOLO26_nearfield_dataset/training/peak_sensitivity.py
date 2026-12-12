"""Check whether a simple relative threshold explains the weak-source failures."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from evaluate_baseline import CLASSES, CONF, save_csv
from multi_peak_study import propose, score_centers
from pair_distance_study import scene
from ring_center_study import RING, SEARCH, peak, responses


def run(weights, output, device):
    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = YOLO(str(weights))
    if model.names != dict(enumerate(CLASSES)):
        raise ValueError("Unexpected class order")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    # Same matched pairs plus one-source controls, retaining alternating positions.
    for seed in range(26121300, 26121308):
        for gap, z, condition in product((18, 24, 32, 44), (80, 100, 120), ("CC", "CW", "WC", "WW", "C", "W")):
            single = seed % 2 if len(condition) == 1 else None
            strength = condition * 2 if single is not None else condition
            gray, xy, _ = scene(seed, gap, strength, z, single=single)
            result = model.predict(np.repeat(gray[..., None], 3, axis=2), device=device, imgsz=len(gray),
                                   rect=False, half=False, conf=.001, max_det=300, verbose=False)[0]
            regions = [box for *box, conf, cls in result.boxes.data.tolist() if CLASSES[int(cls)] == RING and conf >= CONF]
            maps = {k: v for k, v in responses(gray.astype(np.float32)) if k in ("radial", "radial_linear")}
            for fraction in (.1, .2, 1/3, .5):
                peaks = propose(maps["radial"], regions, fraction)
                points = [peak(maps["radial_linear"], p, SEARCH//2, nearest=False)[1] for p in peaks]
                rows.append(dict(seed=seed, spacing_px=gap, z_mm=z, strength=condition, fraction=fraction,
                                 **score_centers(xy, points)))
        print(f"Group {seed} complete", flush=True)
    save_csv(output / "sensitivity.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run(args.weights, args.output, args.device)
