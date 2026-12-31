from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import torch

from .config import make_scene_config
from .generate_dataset import _save_gray, _sha256, _write_labels
from .renderer import render_scene


DISTRIBUTION = (
    ("train", "D2", 40), ("train", "D3", 70), ("train", "D4", 120),
    ("train", "D5", 130), ("train", "D6", 80), ("train", "D7", 40),
    ("train", "D8", 20),
    ("val", "D3", 10), ("val", "D4", 20), ("val", "D5", 25),
    ("val", "D6", 20), ("val", "D7", 15), ("val", "D8", 10),
    ("test_standard", "D2", 40), ("test_standard", "D3", 60),
    ("test_hard", "D4", 15), ("test_hard", "D5", 25), ("test_hard", "D6", 25),
    ("test_hard", "D7", 20), ("test_hard", "D8", 10), ("test_hard", "D9", 5),
)


def _write_yaml(root: Path, name: str, test_folder: str) -> None:
    (root / name).write_text(
        f"path: {root.resolve().as_posix()}\n"
        "train: images/train\nval: images/val\n"
        f"test: images/{test_folder}\n"
        "names:\n  0: diffraction_ring\n  1: dark_spot\n",
        encoding="utf-8",
    )


def generate(args: argparse.Namespace) -> Path:
    device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    root = args.output
    for split in ("train", "val", "test_standard", "test_hard"):
        for folder in ("images", "images16", "labels", "metadata"):
            (root / folder / split).mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    cursor = 0
    generated_groups = 0
    for group_index, (split, density, expected) in enumerate(DISTRIBUTION):
        if args.limit_groups and generated_groups >= args.limit_groups:
            break
        generated_groups += 1
        target = min(expected, args.limit_per_group) if args.limit_per_group else expected
        accepted = 0
        attempts = 0
        style_cycle = ("mixed", "crowded", "weak", "mixed", "crowded")
        while accepted < target and attempts < target * args.max_attempts_per_scene:
            attempts += 1
            seed = args.seed + cursor + attempts - 1
            style = style_cycle[accepted % len(style_cycle)]
            cfg = make_scene_config(seed=seed, style=style, density=density, n=args.size,
                                    samples_per_pixel=args.samples_per_pixel,
                                    guard_sensor_pixels=args.guard_pixels)
            started = time.perf_counter()
            result = render_scene(cfg, device=device)
            elapsed = time.perf_counter() - started
            accepted += 1
            stem = f"{split}_{density.lower()}_{accepted:05d}_{style}"
            image_rel = Path("images") / split / f"{stem}.png"
            image16_rel = Path("images16") / split / f"{stem}.png"
            label_rel = Path("labels") / split / f"{stem}.txt"
            metadata_rel = Path("metadata") / split / f"{stem}.json"
            _save_gray(result.camera_image, root / image_rel, 8)
            _save_gray(result.camera_image, root / image16_rel, 16)
            _write_labels(result.yolo_labels(), root / label_rel)
            metadata = {
                "image": image_rel.as_posix(),
                "image16": image16_rel.as_posix(),
                "label": label_rel.as_posix(),
                "seed": seed,
                "density": density,
                "style": style,
                "split": split,
                "device": str(device),
                "render_seconds": elapsed,
                "source_rings": len(cfg.rings),
                "source_dark_spots": len(cfg.dark_spots),
                "exported_labels": int(result.boxes_xyxy.shape[0]),
                "configuration": cfg.to_jsonable(),
                "checks": result.checks,
            }
            (root / metadata_rel).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            manifest.append({**metadata, "sha256": _sha256(root / image_rel)})
            print(f"[{split} {density}] {accepted}/{target} {elapsed:.2f}s on {device}")
        if accepted != target:
            raise RuntimeError(f"generated {accepted}/{target} scenes for {split} {density}")
        cursor += expected
        if args.limit_groups and generated_groups >= args.limit_groups:
            break
    _write_yaml(root, "data_main.yaml", "test_hard")
    _write_yaml(root, "data_standard.yaml", "test_standard")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["split", "density", "style", "image", "label", "seed", "device", "render_seconds", "sha256"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in manifest:
            writer.writerow({key: row.get(key, "") for key in fields})
    spec = {
        "profile": "pytorch_nearfield_v1",
        "generated_records": len(manifest),
        "requested_distribution": [{"split": s, "density": d, "count": c} for s, d, c in DISTRIBUTION],
        "size": args.size,
        "samples_per_pixel": args.samples_per_pixel,
        "guard_pixels": args.guard_pixels,
        "seed": args.seed,
        "device": str(device),
        "annotation_policy": "physical_screen_support_estimate",
    }
    (root / "dataset_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the complete density-stratified PyTorch dataset")
    parser.add_argument("--output", type=Path, default=Path("nearfield_pytorch_final"))
    parser.add_argument("--seed", type=int, default=20800000)
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--samples-per-pixel", type=int, default=2)
    parser.add_argument("--guard-pixels", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-attempts-per-scene", type=int, default=24)
    parser.add_argument("--limit-groups", type=int, default=0, help="Generate only the first N distribution groups for smoke tests")
    parser.add_argument("--limit-per-group", type=int, default=0, help="Cap scenes per selected group for smoke tests")
    args = parser.parse_args()
    output = generate(args)
    print(f"Final dataset saved to {output.resolve()}")


if __name__ == "__main__":
    main()
