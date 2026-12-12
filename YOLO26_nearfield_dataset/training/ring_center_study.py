"""Exploratory v4 ablation: distinguish ring multiplicity from center localization.

Input is the output directory of evaluate_baseline.py. No ground-truth geometry
is passed to the proposal refinement functions. Coordinates denote pixel edges.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from evaluate_baseline import CLASSES, CONF, iou, load_parent, match, save_csv, suppress
from train_yolo26_baseline import DATA, prepare_v4_data, audit_data, write_json

RING = CLASSES[0]
# Nominal simulation parameters, in micrometers. Not a camera calibration.
RF = np.sqrt(0.351 * 100_000) / 16
SEARCH = int(np.ceil(RF))
MODES = ("raw", "box_nms", "group_only", "radial", "chirp_only",
         "radial_linear", "radial_z80", "radial_z100", "radial_z120")


def center(box):
    return np.asarray(box).reshape(2, 2).mean(axis=0)


def responses(pixels):
    """Radial gradient alignment and DC-rejected, windowed quadrature correlations."""
    width = int(np.ceil(3 * RF))
    y, x = np.mgrid[-width:width+1, -width:width+1]
    r2 = x*x + y*y
    window = np.exp(-r2 / (2 * RF**2))
    gx = cv2.Sobel(pixels, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(pixels, cv2.CV_32F, 0, 1)
    norm = np.hypot(gx, gy) + 1e-5

    def correlate(array, kernel):
        return cv2.filter2D(array, -1, kernel)

    # Double-angle voting treats the dark and bright fringe edges symmetrically.
    radial = (correlate((gx*gx-gy*gy)/norm, window*(x*x-y*y)/(r2+1e-8))
              + correlate(2*gx*gy/norm, window*2*x*y/(r2+1e-8)))
    yield "radial", radial
    for mode, z in (("radial_z100", 100), ("radial_z80", 80), ("radial_z120", 120), ("radial_linear", None)):
        # The linear control matches the nominal phase derivative at r=RF.
        phase = 2*np.pi*np.sqrt(r2)/RF if z is None else np.pi*r2/(RF**2 * z/100)
        wave = np.exp(1j*phase)
        kernel = window * (wave - (window * wave).sum() / window.sum())
        yield mode, np.hypot(correlate(pixels, kernel.real), correlate(pixels, kernel.imag))


def peak(score, xy, radius, nearest):
    """Pick an interior 3x3 maximum and use separable parabolas for subpixel position."""
    cx, cy = xy
    h, w = score.shape
    x0, y0 = max(int(cx)-radius-1, 0), max(int(cy)-radius-1, 0)
    patch = score[y0:int(cy)+radius+2, x0:int(cx)+radius+2]
    y, x = np.where(patch == cv2.dilate(patch, np.ones((3, 3), np.uint8)))
    y, x = y+y0, x+x0
    d2 = (x+.5-cx)**2 + (y+.5-cy)**2
    v = score[y, x]
    ok = (x > 0) & (x < w-1) & (y > 0) & (y < h-1) & (d2 <= radius**2) & (v > 0)
    if not ok.any():
        return None, xy
    if nearest:
        ok &= v >= v[ok].max() / 3
        k = np.argmin(np.where(ok, d2, np.inf))
    else:
        k = np.argmax(np.where(ok, v, -np.inf))
    i, j = int(x[k]), int(y[k])

    def offset(left, middle, right):
        return .5 * (left - right) / min(left - 2*middle + right, -1e-12)

    dx = offset(*map(float, score[j, i-1:i+2]))
    dy = offset(*map(float, score[j-1:j+2, i]))
    return (i, j), np.array([i+.5+dx, j+.5+dy])


def translated(pred, xy, shape):
    delta = xy - center(pred["box"])
    box = np.asarray(pred["box"]).reshape(2, 2) + delta
    return {**pred, "box": np.clip(box, 0, shape[::-1]).ravel().tolist()}


def group_proposals(predictions, score):
    """Only proposals associated with the same integer peak compete for one source."""
    groups, used = [], set()
    for pred in sorted(predictions, key=lambda p: -p["score"]):
        key, xy = peak(score, center(pred["box"]), SEARCH, nearest=True)
        if key is not None:
            if key in used:
                continue
            used.add(key)
        groups.append((pred, xy))
    return groups


def refine(pixels, predictions):
    """Ablate the association and localization stages on identical ring candidates."""
    proposals = [p for p in predictions if p["class"] == RING and p["score"] >= CONF]
    if not proposals:
        return {mode: [] for mode in MODES}
    out = {"raw": proposals, "box_nms": suppress(proposals)}
    for mode, score in responses(pixels):
        if mode == "radial":
            groups = group_proposals(proposals, score)
            out["group_only"] = [p for p, _ in groups]
            out[mode] = [translated(p, xy, pixels.shape) for p, xy in groups]
            continue
        if mode == "radial_z100":
            out["chirp_only"] = [translated(p, xy, pixels.shape) for p, xy in group_proposals(proposals, score)]
        out[mode] = [translated(p, peak(score, xy, SEARCH//2, nearest=False)[1], pixels.shape)
                     for p, xy in groups]
    return out


def source_truth(image):
    """Verify that v4 ring box midpoints actually coincide with the simulated source centers."""
    truth = [t for t in load_parent(image)[1] if t["class"] == RING]
    meta = DATA.parent / "metadata" / "val" / image.with_suffix(".json").name
    cfg = json.loads(meta.read_text(encoding="utf-8-sig"))["configuration"]
    sources = {s["id"]: s for s in cfg["rings"]}
    for t in truth:
        s = sources[t["id"]]
        xy = cfg["N"]/2 + np.array([s["x_m"], s["y_m"]])/cfg["objectPixelPitch_m"]
        if not np.allclose(center(t["box"]), xy, atol=1e-5, rtol=0):
            raise ValueError(f"Ring box midpoint mismatch in {image.name}")
        t["xy"] = xy
    return truth


def measure(name, mode, truth, predictions, rows):
    hits, fp = match(truth, predictions)
    errors = {i: float(np.linalg.norm(center(p["box"]) - truth[i]["xy"])) for i, (p, _) in hits.items()}
    for i, obj in enumerate(truth):
        p, overlap = hits.get(i, (None, None))
        px, py = center(p["box"]) if p else (None, None)
        rows.append(dict(image=name, mode=mode, ring_id=obj["id"], overlap=obj["overlap"],
                         gt_x=obj["xy"][0], gt_y=obj["xy"][1], pred_x=px, pred_y=py,
                         iou=overlap, error_px=errors.get(i)))
    pairs = [(i, j) for i, j in combinations(range(len(truth)), 2) if iou(truth[i]["box"], truth[j]["box"]) > 0]
    result = dict(image=name, mode=mode, rings=len(truth), tp=len(hits), fp=len(fp), fn=len(truth)-len(hits),
                  pairs=len(pairs), both=sum(i in hits and j in hits for i, j in pairs))
    for tol in (1, 2, 3):
        precise = {i for i, e in errors.items() if e <= tol}
        result[f"within_{tol}px"] = len(precise)
        result[f"both_{tol}px"] = sum(i in precise and j in precise for i, j in pairs)
    return result


def run(evaluation, output):
    summary = json.loads((evaluation / "summary.json").read_text(encoding="utf-8"))
    if summary["confidence"] != CONF or summary["match_iou"] != 0.5:
        raise ValueError("Inconsistent matching settings")
    predictions = json.loads((evaluation / "2048/predictions.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    data = prepare_v4_data(output / "lists")
    if audit_data(data)["val"]["content_sha256"] != summary["content_sha256"]["val"]:
        raise ValueError("Validation images or labels have changed")
    images = [Path(line) for line in (data.parent / "val.txt").read_text(encoding="utf-8").splitlines()]
    if set(predictions) != {p.name for p in images}:
        raise ValueError("Unexpected prediction keys")
    rows, scenes = [], []
    for image in images:
        with Image.open(image) as im:
            variants = refine(np.asarray(im, dtype=np.float32), predictions[image.name])
        truth = source_truth(image)
        for mode in MODES:
            scenes.append(measure(image.name, mode, truth, variants[mode], rows))
    stats = {}
    for mode in MODES:
        counts = {k: sum(s[k] for s in scenes if s["mode"] == mode) for k in list(scenes[0])[2:]}
        for group, overlap in (("all", None), ("overlap", True), ("isolated", False)):
            values = [r["error_px"] for r in rows if r["mode"] == mode and r["error_px"] is not None
                      and (overlap is None or r["overlap"] == overlap)]
            counts[group] = {"n": len(values), "median_px": float(np.median(values)),
                             "p95_px": float(np.percentile(values, 95))} if values else {"n": 0}
        stats[mode] = counts
    save_csv(output / "centers.csv", rows)
    save_csv(output / "by_scene.csv", scenes)
    write_json(output / "results.json", {"weights_sha256": summary["weights_sha256"],
               "opencv": cv2.__version__, "numpy": np.__version__, "fresnel_radius_px": RF, "results": stats})
    print(f"Ring-center ablation completed: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    run(args.evaluation, args.evaluation / "ring_centers")
