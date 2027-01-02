from pytorch_nearfield.generate_final_dataset import DISTRIBUTION


def test_half_size_distribution_is_four_hundred_parent_images():
    totals = {}
    for split, density, count in DISTRIBUTION:
        totals[split] = totals.get(split, 0) + count
    assert totals == {
        "train": 250,
        "val": 50,
        "test_standard": 50,
        "test_hard": 50,
    }
    assert sum(totals.values()) == 400
