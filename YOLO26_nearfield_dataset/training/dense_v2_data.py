"""Fresh calibration and evaluation geometry. Keep v1 images for fitting only."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

import dense_dataset
import dense_detect

VERSION = "dense-v2"
SPLITS = {"cal": range(413000, 413012), "eval": range(414000, 414024)}


def asymmetric(seed):
    origin, offsets, radii, bg, noise, scale = dense_dataset.layout(seed)
    rng = np.random.default_rng([seed, 207])
    angle = np.arctan2(offsets[1, 1], offsets[1, 0]) + np.deg2rad(rng.uniform(65, 110))
    offsets[2] = rng.uniform(1.02, 1.32) * np.array([np.cos(angle), np.sin(angle)])
    return origin, offsets, radii, bg, noise, scale


def read(root, split):
    return dense_detect.read_split(root, split, seeds_by_split=SPLITS, version=VERSION)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["render", "detect"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    p.add_argument("--boxes", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if args.action == "render":
        dense_dataset.build(args.data, args.workers, geometry=asymmetric, seeds_by_split=SPLITS, version=VERSION)
    else:
        if not (args.weights and args.boxes):
            p.error("detect requires --weights and --boxes")
        cv2.setNumThreads(1)
        torch.set_num_threads(3)
        dense_detect.detect(args.data, args.weights, args.boxes, args.device,
                            seeds_by_split=SPLITS, version=VERSION)
