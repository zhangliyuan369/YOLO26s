from pytorch_nearfield.config import make_scene_config


def test_config_is_reproducible():
    a = make_scene_config(seed=7, density="D2", n=128)
    b = make_scene_config(seed=7, density="D2", n=128)
    assert a.to_jsonable() == b.to_jsonable()


def test_density_increases_sources():
    low = make_scene_config(seed=7, density="D2", n=128)
    high = make_scene_config(seed=7, density="D4", n=128)
    assert len(high.rings) > len(low.rings)
    assert len(high.dark_spots) > len(low.dark_spots)
