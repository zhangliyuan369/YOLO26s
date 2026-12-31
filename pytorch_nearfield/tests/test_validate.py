from pathlib import Path

from pytorch_nearfield.validate_dataset import validate


def test_validate_empty_dataset(tmp_path: Path):
    for name in ("images", "labels", "metadata"):
        (tmp_path / name).mkdir()
    assert validate(tmp_path) == {"images": 0, "labels": 0, "metadata": 0, "objects": 0}
