"""Evaluate a near-field checkpoint on the nine v4 development parents, without test data."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from itertools import combinations
from pathlib import Path
import platform

import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator

from train_yolo26_baseline import NATIVE_VAL_SIZE, ROOT, audit_data, prepare_v4_data, sha256, write_json

CLASSES = ("diffraction_ring", "dark_spot")
CONF = 0.25
MATCH_IOU = 0.50


class ParentValidator(DetectionValidator):
    """Use the stock AP computation and keep full-precision predictions for the separate error audit."""

    def init_metrics(self, model):
        super().init_metrics(model)
        self.predictions = {}

    def update_metrics(self, preds, batch):
        shape = list(batch["img"].shape)
        if shape != [1, 3, self.args.imgsz, self.args.imgsz]:
            raise RuntimeError(f"Unexpected validation input {shape}")
        parent = self._prepare_batch(0, batch)
        name = Path(parent["im_file"]).name
        if tuple(parent["ori_shape"]) != (NATIVE_VAL_SIZE, NATIVE_VAL_SIZE) or name in self.predictions:
            raise RuntimeError(f"Invalid or repeated validation parent: {name}")
        super().update_metrics(preds, batch)
        pred = self.scale_preds(preds[0], parent)
        self.predictions[name] = [
            {"class": CLASSES[int(cls)], "score": score, "box": box}
            for cls, score, box in zip(pred["cls"].tolist(), pred["conf"].tolist(), pred["bboxes"].tolist())
        ]


def validate(weights, data, size, device, output):
    model = YOLO(str(weights))
    if model.names != dict(enumerate(CLASSES)):
        raise ValueError(f"Expected v4 class order, got {model.names}")
    validator = ParentValidator(args=dict(
        model=str(weights), data=str(data), split="val", mode="val", task="detect",
        device=device, imgsz=size, batch=1, rect=False, workers=0, half=False,
        conf=0.001, max_det=300, plots=False, project=str(output), name=str(size),
    ))
    validator(model=model.model)
    metrics = validator.metrics
    keys = ("precision", "recall", "AP50", "AP50-95")
    results = {"all": dict(zip(keys, map(float, metrics.mean_results())))}
    for i, cls in enumerate(metrics.ap_class_index):
        results[CLASSES[int(cls)]] = dict(zip(keys, map(float, metrics.class_result(i))))
    write_json(output / str(size) / "predictions.json", validator.predictions)
    return validator.predictions, {
        "verified_tensor_shape": [1, 3, size, size], "end2end": bool(validator.end2end),
        "ultralytics": results,
    }


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    union = (a[2]-a[0]) * (a[3]-a[1]) + (b[2]-b[0]) * (b[3]-b[1]) - w*h
    return w*h / union


def match(truth, predictions):
    """Greedy by confidence within one parent. A prediction and a source can each score once."""
    hits, extras = {}, []
    for pred in sorted(predictions, key=lambda p: p["score"], reverse=True):
        if pred["score"] < CONF:
            continue
        candidates = ((iou(obj["box"], pred["box"]), i) for i, obj in enumerate(truth)
                      if obj["class"] == pred["class"] and i not in hits)
        overlap, idx = max(candidates, default=(0, None))
        if overlap >= MATCH_IOU:
            hits[idx] = (pred, overlap)
        else:
            extras.append(pred)
    return hits, extras


def load_parent(image):
    """Link each YOLO row to its simulator source only after checking class and coordinates."""
    root = image.parents[2]
    metadata = root / "metadata" / "val" / image.with_suffix(".json").name
    meta = json.loads(metadata.read_text(encoding="utf-8-sig"))
    if (meta["split"] != "val" or meta["image"] != image.name
            or meta["annotationRuleVersion"] != "ring-source-instance-v4"):
        raise ValueError(f"Unexpected metadata: {metadata}")
    label = root / "labels" / "val" / image.with_suffix(".txt").name
    rows = [row.split() for row in label.read_text(encoding="utf-8-sig").splitlines() if row.strip()]
    truth = []
    for row, obj in zip(rows, meta["annotations"], strict=True):
        cls = int(row[0])
        x, y, w, h = np.array(row[1:], dtype=float) * NATIVE_VAL_SIZE
        box = [x-w/2, y-h/2, x+w/2, y+h/2]
        if (not obj["visible"] or obj["className"] != CLASSES[cls]
                or not np.allclose(obj["box_px"], box, atol=1e-5, rtol=0)):
            raise ValueError(f"Metadata does not match label {label} at row {len(truth)+1}")
        sources = meta["configuration"]["rings" if cls == 0 else "darkSpots"]
        source = next(s for s in sources if s["id"] == obj["id"])
        truth.append({"class": CLASSES[cls], "id": obj["id"], "box": box,
                      "radius_um": round(source["radius_m"] * 1e6, 4),
                      "shape": source.get("shapeFamily", "")})
    rings = [t for t in truth if t["class"] == CLASSES[0]]
    for t in rings:
        t["overlap"] = any(t is not other and iou(t["box"], other["box"]) > 0 for other in rings)
    return meta["style"], truth


def suppress(predictions, threshold=0.65):
    """Optional class-wise NMS for diagnosis only, matching merge_nearfield_predictions.m."""
    kept = []
    for pred in sorted(predictions, key=lambda p: p["score"], reverse=True):
        if pred["score"] >= CONF and not any(
            q["class"] == pred["class"] and iou(q["box"], pred["box"]) > threshold for q in kept
        ):
            kept.append(pred)
    return kept


def predict_crop(model, image, device):
    size = image.shape[0]
    result = model.predict(image, imgsz=size, device=device, rect=False, half=False,
                           conf=0.001, max_det=300, verbose=False)[0]
    return [{"class": CLASSES[int(cls)], "score": score, "box": box}
            for *box, score, cls in result.boxes.data.tolist() if score >= CONF]


def project_tile(box, dx, dy):
    """Ignore truncated detections at internal seams only. Coordinates are pixel edges."""
    x1, y1, x2, y2 = box
    if ((dx > 0 and x1 <= 2) or (dy > 0 and y1 <= 2)
            or (dx + 768 < NATIVE_VAL_SIZE and x2 >= 766)
            or (dy + 768 < NATIVE_VAL_SIZE and y2 >= 766)):
        return None
    return [x1+dx, y1+dy, x2+dx, y2+dy]


def sliding_window(model, image, device):
    import cv2

    pixels = cv2.imdecode(np.fromfile(image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if pixels.shape != (NATIVE_VAL_SIZE, NATIVE_VAL_SIZE, 3):
        raise ValueError(f"Unexpected image size for {image}")
    detections = []
    for y in (0, 640, 1280):
        for x in (0, 640, 1280):
            tile = pixels[y:y+768, x:x+768]
            for pred in predict_crop(model, tile, device):
                box = project_tile(pred["box"], x, y)
                if box is not None:
                    detections.append({**pred, "box": box})
    return suppress(detections)


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pair_controls(model, device, output):
    """The two-seed paired crops are separate calibration data, never additional validation parents."""
    import cv2

    base = ROOT / "separability_experiments" / "ring_spacing_boundary_v1_20261208_230125"
    with (base / "case_metrics.csv").open(encoding="utf-8-sig") as stream:
        cases = list(csv.DictReader(stream))
    if len({case["caseId"] for case in cases}) != 54 or len(cases) != 54:
        raise ValueError("Expected the 54 v4 pair controls")
    rows = []
    for case in cases:
        image = base / case["imageFile"]
        pixels = cv2.imdecode(np.fromfile(image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if pixels.shape != (256, 256, 3):
            raise ValueError(f"Unexpected calibration resolution: {image}")
        label = base / "labels_v4_complete" / "labels" / (case["caseId"] + ".txt")
        truth = []
        for cls, x, y, w, h in np.loadtxt(label, ndmin=2):
            if cls != 0:
                raise ValueError(f"Expected rings only: {label}")
            truth.append({"class": CLASSES[0], "box": [(x-w/2)*256, (y-h/2)*256, (x+w/2)*256, (y+h/2)*256]})
        if len(truth) != 2:
            raise ValueError(f"Expected two rings: {label}")
        pred = predict_crop(model, pixels, device)
        row = {k: case[k] for k in ("caseId", "seed", "radius_um", "strengthCondition", "requestedSpacingRatio")}
        row["gt_iou"] = iou(truth[0]["box"], truth[1]["box"])
        for key, boxes in (("raw", pred), ("nms", suppress(pred))):
            hits, extras = match(truth, boxes)
            row[key+"_tp"] = len(hits)
            row[key+"_fp"] = len(extras)
        rows.append(row)
    save_csv(output / "pair_controls.csv", rows)
    return {key: {"pairs_detected": sum(row[key+"_tp"] == 2 for row in rows),
                  "tp": sum(row[key+"_tp"] for row in rows), "fp": sum(row[key+"_fp"] for row in rows)}
            for key in ("raw", "nms")}


def fp_type(pred, truth):
    # Same-class IoU >= 0.50 after greedy matching implies that target is already assigned.
    for same, reason in ((True, "duplicate"), (False, "other_class")):
        if any((obj["class"] == pred["class"]) == same and iou(obj["box"], pred["box"]) >= MATCH_IOU
               for obj in truth):
            return reason
    return "unmatched"


def diagnose(parents, predictions, method, records):
    if parents.keys() != predictions.keys():
        raise ValueError("Predictions and validation parents differ")
    counts = {cls: {"tp": 0, "fp": 0, "fn": 0} for cls in CLASSES}
    groups, scenes = {}, {}
    pairs = {"both_detected": 0, "total": 0}
    center_errors = {"overlap": [], "isolated": []}
    reasons = {"duplicate": 0, "other_class": 0, "unmatched": 0}
    for image, (style, truth) in parents.items():
        hits, extras = match(truth, predictions[image])
        scenes[image] = {"tp": len(hits), "fp": len(extras), "fn": len(truth) - len(hits)}
        rings = [i for i, obj in enumerate(truth) if obj["class"] == CLASSES[0]]
        for i, j in combinations(rings, 2):
            if iou(truth[i]["box"], truth[j]["box"]) > 0:
                pairs["total"] += 1
                pairs["both_detected"] += int(i in hits and j in hits)
        for i, obj in enumerate(truth):
            cls = obj["class"]
            status = "tp" if i in hits else "fn"
            counts[cls][status] += 1
            tags = [f"{cls}/{style}"]
            if cls == CLASSES[0]:
                group = "overlap" if obj["overlap"] else "isolated"
                tags += [f"radius/{obj['radius_um']:g}um", group]
                if i in hits:
                    delta = np.subtract(hits[i][0]["box"], obj["box"]).reshape(2, 2)
                    center_errors[group].append(float(np.linalg.norm(delta.mean(axis=0))))
            else:
                tags += [f"shape/{obj['shape']}"]
            for tag in tags:
                groups.setdefault(tag, {"tp": 0, "fn": 0})[status] += 1
            pred, overlap = hits.get(i, ({}, None))
            records.append(detail_row(method, image, status, cls, obj, pred, overlap))
        for pred in extras:
            cls = pred["class"]
            counts[cls]["fp"] += 1
            reason = fp_type(pred, truth)
            reasons[reason] += 1
            records.append(detail_row(method, image, "fp", cls, {}, pred, None, reason))
    center_stats = {group: {"n": len(values), "median": float(np.median(values)),
                            "p95": float(np.percentile(values, 95))} if values else {"n": 0}
                    for group, values in center_errors.items()}
    return {"classes": counts, "fp_types": reasons, "groups": groups, "parents": scenes,
            "overlapping_ring_pairs": pairs, "matched_ring_center_error_px": center_stats}


def detail_row(method, image, status, cls, obj, pred, overlap, reason=""):
    row = dict(method=method, image=image, status=status, category=cls, fp_type=reason,
               source_id=obj.get("id"), radius_um=obj.get("radius_um"), ring_overlap=obj.get("overlap"),
               dark_shape=obj.get("shape"), confidence=pred.get("score"), match_iou=overlap)
    for key, item in (("gt", obj), ("pred", pred)):
        for axis, value in zip(("x1", "y1", "x2", "y2"), item.get("box", [None]*4)):
            row[f"{key}_{axis}"] = value
    return row


def evaluate(weights, output, device):
    """Always evaluate the frozen v4 list, regardless of the path stored inside the checkpoint."""
    if not weights.is_file():
        raise FileNotFoundError(weights)
    output.mkdir(parents=True, exist_ok=False)
    data = prepare_v4_data(output / "lists")
    audit = audit_data(data)
    images = [Path(line) for line in (data.parent / "val.txt").read_text(encoding="utf-8").splitlines()]
    parents = {image.name: load_parent(image) for image in images}
    if len(parents) != 9 or audit["val"]["label_counts_in_exported_images"] != {0: 130, 1: 55}:
        raise ValueError("Expected 9 validation parents, 130 rings and 55 spots")
    summary = {
        "weights": weights.name, "weights_sha256": sha256(weights), "device": device,
        "python": platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "content_sha256": {s: audit[s]["content_sha256"] for s in ("train", "val")},
        "confidence": CONF, "match_iou": MATCH_IOU, "full_image": {}, "fixed_threshold": {},
        "max_det": 300, "ap_conf_floor": 0.001, "tile_and_pair_nms_iou": 0.65,
    }
    records = []
    fixed = summary["fixed_threshold"]
    for size in (NATIVE_VAL_SIZE, 768):
        predictions, scores = validate(weights, data, size, device, output)
        summary["full_image"][str(size)] = scores
        fixed[str(size)] = diagnose(parents, predictions, str(size), records)
        if size == NATIVE_VAL_SIZE:
            for threshold in (0.50, 0.65, 0.70, 0.80, 0.90):
                method = f"2048_nms_{threshold:.2f}"
                filtered = {k: suppress(v, threshold) for k, v in predictions.items()}
                fixed[method] = diagnose(parents, filtered, method, records)

    model = YOLO(str(weights))
    tiles = {image.name: sliding_window(model, image, device) for image in images}
    fixed["tiles_nms_0.65"] = diagnose(parents, tiles, "tiles_nms_0.65", records)
    summary["calibration_only"] = pair_controls(model, device, output)
    save_csv(output / "detections.csv", records)
    write_json(output / "summary.json", summary)
    print(f"Evaluation completed: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Trained two-class best.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, help="New folder; existing results are never overwritten")
    args = parser.parse_args()
    torch.set_num_threads(4)
    target = args.output or ROOT / "training" / "evaluations" / datetime.now().strftime("%Y%m%d_%H%M%S")
    evaluate(args.weights.resolve(), target.resolve(), args.device)
