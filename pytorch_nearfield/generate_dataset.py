from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from .config import make_scene_config
from .device import resolve_device
from .renderer import render_scene


def _save_gray(image: torch.Tensor, path: Path, bits: int) -> None:
    array = image.detach().cpu().numpy().clip(0.0, 1.0)
    if bits == 16:
        Image.fromarray(np.round(array * 65535.0).astype(np.uint16), mode="I;16").save(path)
    else:
        Image.fromarray(np.round(array * 255.0).astype(np.uint8), mode="L").save(path)


def _write_labels(labels: torch.Tensor, path: Path) -> None:
    rows = labels.detach().cpu().numpy()
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(f"{int(row[0])} {row[1]:.8f} {row[2]:.8f} {row[3]:.8f} {row[4]:.8f}\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PyTorch CUDA near-field scenes")
    parser.add_argument("--output", type=Path, default=Path("nearfield_pytorch_dataset"))
    parser.add_argument("--scenes", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--density", choices=["D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9"], default="D3")
    parser.add_argument("--style", choices=["mixed", "crowded", "weak", "clear"], default="mixed")
    parser.add_argument("--size", type=int, default=512, help="Use 2048 for the production resolution")
    parser.add_argument("--samples-per-pixel", type=int, default=1)
    parser.add_argument("--guard-pixels", type=int, default=64)
    parser.add_argument("--device", default="cuda", help="cuda, cpu, or cuda:0")
    parser.add_argument("--require-cuda", action="store_true", help="fail instead of silently falling back to CPU")
    args = parser.parse_args()
    device = resolve_device(args.device, require_cuda=args.require_cuda)
    root = args.output
    for split in ("images", "images16", "labels", "metadata"):
        (root / split).mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    for index in range(args.scenes):
        seed = args.seed + index
        cfg = make_scene_config(seed=seed, style=args.style, density=args.density, n=args.size,
                                samples_per_pixel=args.samples_per_pixel, guard_sensor_pixels=args.guard_pixels)
        started = time.perf_counter()
        result = render_scene(cfg, device=device)
        elapsed = time.perf_counter() - started
        stem = f"scene_{index:05d}_{args.density.lower()}_{args.style}"
        image_path = root / "images" / f"{stem}.png"
        image16_path = root / "images16" / f"{stem}.png"
        label_path = root / "labels" / f"{stem}.txt"
        metadata_path = root / "metadata" / f"{stem}.json"
        _save_gray(result.camera_image, image_path, 8)
        _save_gray(result.camera_image, image16_path, 16)
        _write_labels(result.yolo_labels(), label_path)
        metadata = {
            "image": str(image_path.relative_to(root)),
            "image16": str(image16_path.relative_to(root)),
            "label": str(label_path.relative_to(root)),
            "seed": seed,
            "density": args.density,
            "style": args.style,
            "device": str(device),
            "render_seconds": elapsed,
            "source_rings": len(cfg.rings),
            "source_dark_spots": len(cfg.dark_spots),
            "exported_labels": int(result.boxes_xyxy.shape[0]),
            "configuration": cfg.to_jsonable(),
            "checks": result.checks,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        manifest.append({**metadata, "sha256": _sha256(image_path)})
        print(f"[{index + 1}/{args.scenes}] {stem} {elapsed:.2f}s on {device}")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["image", "image16", "label", "seed", "density", "style", "device", "render_seconds", "sha256"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in manifest:
            writer.writerow({key: row.get(key, "") for key in fields})
    yaml = root / "data.yaml"
    yaml.write_text(
        f"path: {root.resolve().as_posix()}\ntrain: images\nval: images\ntest: images\nnames:\n  0: diffraction_ring\n  1: dark_spot\n",
        encoding="utf-8",
    )
    print(f"Dataset saved to {root.resolve()}")


if __name__ == "__main__":
    main()
