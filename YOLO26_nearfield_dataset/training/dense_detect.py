"""Cache all ring detections above a fixed confidence for a dense-v1 run."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from PIL import Image
from ultralytics import YOLO

from dense_dataset import SEEDS, SIZE, design, scene_id
from evaluate_baseline import CLASSES, CONF
from train_yolo26_baseline import sha256, write_json


def read_split(root, split, *, seeds_by_split=SEEDS, version="dense-v1", cases=design):
    meta = json.loads((root/"dataset.json").read_text())
    path = root/f"{split}.csv"
    if meta['version'] != version or sha256(path) != meta['splits'][split]:
        raise ValueError("Dataset manifest mismatch")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    expected = [(seed, z, g, s) for seed in seeds_by_split[split] for z, g, s in cases(seed)]
    for r, (seed, z, g, state) in zip(rows, expected, strict=True):
        if (r["scene"] != scene_id(seed, z, g, state) or r["split"] != split
                or int(r["seed"]) != seed or int(r["gap_px"]) != g or int(r["z_mm"]) != z
                or r["state"] != state or int(r["count"]) != (0 if state == "empty" else len(state))):
            raise ValueError("Unexpected split, scene or truth count")
    return rows


def image(root, row):
    path = root/row["split"]/(row["scene"]+".png")
    if sha256(path) != row["sha256"]:
        raise ValueError(f"Image digest mismatch: {path}")
    with Image.open(path) as im:
        if im.mode != 'L' or im.size != (SIZE, SIZE):
            raise ValueError("Expected 256 x 256 grayscale input")
        return np.asarray(im)


def detect(root, weights, out, device, *, seeds_by_split=SEEDS, version="dense-v1", cases=design):
    out.mkdir(parents=True, exist_ok=False)
    digest = sha256(weights)
    model = YOLO(str(weights))
    if model.names != dict(enumerate(CLASSES)):
        raise ValueError("Expected v4 detector")
    for split in seeds_by_split:
        rows = read_split(root, split, seeds_by_split=seeds_by_split, version=version, cases=cases)
        predictions = {}
        for i in range(0, len(rows), 16):
            batch = rows[i:i+16]
            images = [np.repeat(image(root, r)[:, :, None], 3, axis=2) for r in batch]
            results = model.predict(images, imgsz=SIZE, device=device, rect=False, half=False,
                                    conf=.001, max_det=300, verbose=False)
            for r, result in zip(batch, results, strict=True):
                predictions[r['scene']] = sorted(
                    [[*box, score] for *box, score, cls in result.boxes.data.tolist()
                     if int(cls) == 0 and score >= CONF], key=lambda b: -b[-1])
            if i % 160 == 0:
                print(split, len(predictions), flush=True)
        write_json(out/f"{split}.json", predictions)
    write_json(out/"run.json", dict(weights_sha256=digest, data_sha256=sha256(root/"dataset.json"),
               ultralytics=ultralytics.__version__, torch=torch.__version__, device=device, conf=CONF,
               outputs={k: sha256(out/f"{k}.json") for k in seeds_by_split}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "weights", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    detect(args.data, args.weights, args.out, args.device)
