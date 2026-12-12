"""Train YOLO26 on native 768 tiles and validate on native 2048 parent images."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import sys

import numpy as np
from PIL import Image
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.data import build_yolo_dataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import unwrap_model
import yaml

ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = Path(sys.argv[0]).resolve()
DATA = (ROOT / "annotation_experiments" /
        "ring_instance_v4_tpa2d7288a_7b99_480e_93bb_5f8ba02ab87e" /
        "candidate_94_trial" / "baseline_train_tiles_val_parent.yaml")
NATIVE_VAL_SIZE = 2048


class NativeParentTrainer(DetectionTrainer):
    """Keep training at 768 while constructing a separate 2048 validation loader."""

    def check_resume(self, overrides):
        super().check_resume(overrides)
        if self.resume:
            # Resume only the selected run, using the freshly audited local v4 list.
            self.args.data = str(overrides["data"])
            self.args.save_dir = str(Path(self.args.resume).resolve().parents[1])

    def build_dataset(self, img_path, mode="train", batch=None):
        if mode != "val":
            return super().build_dataset(img_path, mode, batch)
        val_args = copy(self.args)
        val_args.imgsz = NATIVE_VAL_SIZE
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        return build_yolo_dataset(
            val_args, img_path, 1, self.data, mode="val", rect=False, stride=stride
        )

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        return super().get_dataloader(
            dataset_path, batch_size=1 if mode == "val" else batch_size,
            rank=rank, mode=mode
        )

    def get_validator(self):
        validator = super().get_validator()
        validator.args.imgsz = NATIVE_VAL_SIZE
        validator.args.batch = 1
        return validator


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_v4_data(output):
    """Rebase the two frozen v4 lists to this checkout, without changing the archived export."""
    cfg = yaml.safe_load(DATA.read_text(encoding="utf-8-sig"))
    if cfg["names"] != {0: "diffraction_ring", 1: "dark_spot"}:
        raise ValueError("Unexpected v4 class order")
    old_root = PurePosixPath(cfg["path"].replace("\\", "/")).parent
    root = DATA.parent.parent
    parents = json.loads((DATA.parent / "manifest.json").read_text(encoding="utf-8-sig"))["scenes"]
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for split in ("train", "val"):
        source = DATA.parent / cfg[split]
        entries = source.read_text(encoding="utf-8-sig").splitlines()
        paths = []
        for entry in entries:
            if not entry.strip():
                continue
            relative = PurePosixPath(entry.strip().replace("\\", "/")).relative_to(old_root)
            image = (root / relative).resolve()
            if not image.is_relative_to(root) or image.parts[-3:-1] != ("images", split):
                raise ValueError(f"Invalid {split} path: {entry}")
            paths.append(image)
        expected = {Path(p["image"].replace("\\", "/")).stem for p in parents if p["split"] == split}
        actual = {re.sub(r"_x\d+_y\d+$", "", p.stem) if split == "train" else p.stem for p in paths}
        if actual != expected:
            raise ValueError(f"{split} parents differ from the frozen v4 split: {actual ^ expected}")
        listing = output / f"{split}.txt"
        listing.write_text("".join(f"{p.as_posix()}\n" for p in paths), encoding="utf-8")
        cfg[split] = listing.name
    cfg["path"] = output.as_posix()
    data = output / "data.yaml"
    data.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return data


def audit_data(data_file):
    cfg = yaml.safe_load(data_file.read_text(encoding="utf-8-sig"))
    base = Path(cfg["path"])
    report = {"data": str(data_file), "data_sha256": sha256(data_file)}
    parents = {}
    for split, expected_size, expected_count in (("train", 768, 603), ("val", 2048, 9)):
        listing = base / cfg[split]
        images = [Path(line.strip()) for line in listing.read_text(encoding="utf-8-sig").splitlines()
                  if line.strip()]
        if len(images) != expected_count or len(set(images)) != len(images):
            raise ValueError(f"Unexpected or duplicate {split} image entries: {len(images)}")
        parent_ids, counts, empty = set(), Counter(), 0
        digest = hashlib.sha256()
        for image in images:
            with Image.open(image) as pixels:
                if pixels.size != (expected_size, expected_size):
                    raise ValueError(f"Unexpected image size: {image}: {pixels.size}")
                pixels.verify()
            if image.parent.parent.name != "images":
                raise ValueError(f"Expected an images/<split> path: {image}")
            label = image.parents[2] / "labels" / image.parent.name / image.with_suffix(".txt").name
            digest.update(f"{image.name} {sha256(image)} {sha256(label)}\n".encode())
            lines = label.read_text(encoding="utf-8-sig").splitlines()
            rows = [[float(x) for x in line.split()] for line in lines if line.strip()]
            if not rows:
                empty += 1
            for row in rows:
                if len(row) != 5:
                    raise ValueError(f"Wrong YOLO row length: {label}")
                cls, x, y, width, height = row
                if (not np.isfinite(row).all() or cls not in (0, 1) or width <= 0 or height <= 0
                    or min(x-width/2, y-height/2) < -1e-6
                    or max(x+width/2, y+height/2) > 1+1e-6):
                    raise ValueError(f"Invalid YOLO row: {label}: {row}")
                counts[int(cls)] += 1
            match = re.match(r"nf_(\d{6})_", image.stem)
            if not match:
                raise ValueError(f"Cannot identify parent scene: {image}")
            parent_ids.add(match.group(1))
        parents[split] = parent_ids
        report[split] = {"images": len(images), "independent_parents": len(parent_ids),
                         "size": expected_size, "empty_images": empty,
                         "label_counts_in_exported_images": dict(counts),
                         "content_sha256": digest.hexdigest(),
                         "image_list_sha256": sha256(listing)}
    if parents["train"] & parents["val"]:
        raise ValueError("Parent-scene leakage between train and validation")
    report["train_val_parent_disjoint"] = True
    return report


def record_start(trainer):
    dataset = trainer.test_loader.dataset
    if dataset.imgsz != NATIVE_VAL_SIZE or trainer.test_loader.batch_size != 1:
        raise RuntimeError("Native parent-image validation configuration was not applied")
    sample = next(iter(trainer.test_loader))
    shape = list(sample["img"].shape)
    if shape != [1, 3, NATIVE_VAL_SIZE, NATIVE_VAL_SIZE]:
        raise RuntimeError(f"Unexpected actual validation tensor: {shape}")
    write_json(trainer.save_dir / "native_validation_check.json", {
        "actual_validation_tensor_shape": shape,
        "train_image_size": trainer.args.imgsz,
        "val_image_size": NATIVE_VAL_SIZE,
        "val_batch": 1,
        "evaluation_scope": "9 complete development-validation parents at native resolution"
    })
    shutil.copy2(__file__, trainer.save_dir / Path(__file__).name)
    entrypoint = ENTRYPOINT
    if entrypoint.is_file() and entrypoint != Path(__file__).resolve():
        shutil.copy2(entrypoint, trainer.save_dir / entrypoint.name)
    print(f"NATIVE VALIDATION VERIFIED: {shape}; train imgsz={trainer.args.imgsz}", flush=True)


def main(default_model="yolo26n"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("yolo26n", "yolo26s"), default=default_model,
                        help="Pretrained model variant; weights must be cached locally")
    parser.add_argument("--smoke", action="store_true", help="One full epoch on all 603 training tiles")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--evaluate", action="store_true",
                        help="Run the v4 development diagnostics on best.pt after successful training")
    parser.add_argument("--resume", type=Path, help="Interrupted v4 run's weights/last.pt")
    parser.add_argument("--bundle", action="store_true", help="Evaluate best.pt and build a local result ZIP")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    args.data = args.data.resolve()
    if args.resume:
        args.resume = args.resume.resolve()
        if args.smoke or args.check_only or args.data != DATA:
            parser.error("Resume is only for interrupted default v4 runs")
        if args.resume.name != "last.pt" or args.resume.parent.name != "weights" or not args.resume.is_file():
            parser.error("Provide the original run's existing weights/last.pt")
    if (args.bundle or args.evaluate) and args.data != DATA:
        parser.error("--evaluate and --bundle require the bundled v4 baseline")
    if args.epochs < 1 or args.batch < 1:
        parser.error("epochs and batch must be positive")
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; review the environment before starting GPU training")
    torch.set_num_threads(4)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_name = f"{'smoke' if args.smoke else 'baseline'}_{args.model}_{stamp}"
    plans_dir = ROOT / "training" / "plans"
    if args.data == DATA:
        args.data = prepare_v4_data(plans_dir / run_name)
    audit = audit_data(args.data)
    weights = ROOT / "training" / "weights" / f"{args.model}.pt"
    if not weights.is_file() or weights.stat().st_size == 0:
        raise FileNotFoundError(f"Local pretrained weights are missing: {weights}")
    plan = {
        "purpose": "one-epoch pipeline check" if args.smoke else "exploratory synthetic-data baseline",
        "model": weights.name, "initial_weights_sha256": sha256(weights),
        "entrypoint": ENTRYPOINT.name,
        "epochs": 1 if args.smoke else args.epochs,
        "train_imgsz": 768, "val_imgsz": NATIVE_VAL_SIZE, "val_batch": 1,
        "seed": 20261209, "batch": args.batch, "device": args.device,
        "python": platform.python_version(), "torch": torch.__version__,
        "ultralytics": ultralytics.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "data_audit": audit,
        "limitations": "Development candidates; full visual sign-off and final held-out test set remain pending."
    }
    if args.resume:
        prior = args.resume.parents[1] / "run_plan.json"
        saved = json.loads(prior.read_text(encoding="utf-8"))
        if saved["model"] != plan["model"] or saved["initial_weights_sha256"] != plan["initial_weights_sha256"]:
            raise ValueError("Resume model differs from the original run")
        for split in ("train", "val"):
            if saved["data_audit"][split]["content_sha256"] != audit[split]["content_sha256"]:
                raise ValueError("Cannot resume with different training or validation data")
        plan.update(epochs=saved["epochs"], batch=saved["batch"], resumed_from=sha256(args.resume))
    write_json(plans_dir / f"{run_name}.json", plan)
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if args.check_only:
        print("PREFLIGHT PASSED", flush=True)
        return
    # The installed AMP check opens yolo26n.pt relative to the process directory.
    # Use this verified local cache so its check does not trigger another download.
    os.chdir(weights.parent)
    model = YOLO(str(args.resume or weights))
    if args.resume:
        ckpt = model.ckpt
        if (ckpt.get("optimizer") is None or not 0 <= ckpt.get("epoch", -1) < plan["epochs"]-1
                or ckpt["train_args"]["epochs"] != plan["epochs"]):
            raise ValueError("Checkpoint is finished, stripped or differs from run_plan.json")
    expected_scale = args.model.removeprefix("yolo26")
    actual_scale = model.model.yaml.get("scale")
    if actual_scale != expected_scale:
        raise RuntimeError(f"Wrong model scale: expected {expected_scale}, got {actual_scale}")
    plan["verified_model_scale"] = actual_scale
    plan["initial_model_parameters"] = sum(p.numel() for p in model.model.parameters())
    write_json(plans_dir / f"{run_name}.json", plan)
    model.add_callback("on_train_start", record_start)

    def record_plan(trainer):
        write_json(trainer.save_dir / "run_plan.json", plan)

    model.add_callback("on_train_start", record_plan)
    model.train(
        trainer=NativeParentTrainer, data=str(args.data.resolve()), resume=bool(args.resume),
        epochs=plan["epochs"], imgsz=768, batch=plan["batch"], device=args.device,
        workers=0, cache=False, seed=20261209, deterministic=True,
        pretrained=True, optimizer="AdamW", lr0=0.001, patience=15,
        amp=True, rect=False, multi_scale=False,
        mosaic=0.0, close_mosaic=0, mixup=0.0, copy_paste=0.0,
        scale=0.0, translate=0.0, degrees=0.0, shear=0.0, perspective=0.0,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, fliplr=0.5, flipud=0.5,
        project=str(ROOT / "training" / "runs"), name=run_name,
        exist_ok=False, plots=True, save=True, val=True, max_det=300
    )
    actual_run = Path(model.trainer.save_dir)
    plan["output_directory"] = str(actual_run)
    plan["epochs_completed"] = len((actual_run / "results.csv").read_text().strip().splitlines()) - 1
    plan["best_weights_sha256"] = sha256(actual_run / "weights" / "best.pt")
    plan["status"] = "completed"
    write_json(actual_run / "run_summary.json", plan)
    print(f"TRAINING COMPLETED: {actual_run}", flush=True)
    if args.bundle:
        from baseline_bundle import finish

        finish(actual_run, args.device)
    elif args.evaluate:
        from evaluate_baseline import evaluate

        evaluate(actual_run / "weights" / "best.pt", actual_run / "diagnostics", args.device)


if __name__ == "__main__":
    main()

