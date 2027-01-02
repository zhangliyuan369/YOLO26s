from __future__ import annotations

import argparse
import json
from pathlib import Path


def validate(root: Path) -> dict[str, int]:
    images = sorted((root / "images").rglob("*.png"))
    labels = sorted((root / "labels").rglob("*.txt"))
    metadata = sorted((root / "metadata").rglob("*.json"))
    def relative_stem(path: Path, folder: str) -> str:
        return path.relative_to(root / folder).with_suffix("").as_posix()
    label_names = {relative_stem(path, "labels") for path in labels}
    image_names = {relative_stem(path, "images") for path in images}
    metadata_names = {relative_stem(path, "metadata") for path in metadata}
    if image_names != label_names or image_names != metadata_names:
        raise AssertionError("image, label, and metadata stems do not match")
    label_count = 0
    for path in labels:
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                raise AssertionError(f"invalid YOLO row in {path}")
            values = [float(value) for value in parts]
            if int(values[0]) not in (0, 1):
                raise AssertionError(f"invalid class in {path}")
            if any(value < 0 or value > 1 for value in values[1:]):
                raise AssertionError(f"out-of-range normalized box in {path}")
            if values[3] <= 0 or values[4] <= 0:
                raise AssertionError(f"zero-sized box in {path}")
            label_count += 1
    for path in metadata:
        json.loads(path.read_text(encoding="utf-8"))
    return {"images": len(images), "labels": len(labels), "metadata": len(metadata), "objects": label_count}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    summary = validate(args.root)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
