"""Augmentation sampler: frequencies and ranges match AugmentConfig (= upstream DeepSketch values), draws are
reproducible, and the dataset gives the same item for the same (seed, round, index)."""
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from techvec.training.augment import AugmentConfig, sample_params

N = 20000
BRUSHES = ["1", "2", "3"]


def draws(cfg, seed=0, n=N):
    rng = np.random.default_rng(seed)
    return [sample_params(cfg, rng, BRUSHES) for _ in range(n)]


def close(freq, p, n=N):
    """within 4 standard deviations of a binomial proportion"""
    return abs(freq - p) <= 4 * np.sqrt(max(p * (1 - p), 1e-12) / n)


def test_frequencies_and_ranges():
    cfg = AugmentConfig(background=True, jpeg=True)
    ps = draws(cfg)
    mean = lambda f: float(np.mean([f(p) for p in ps]))
    assert close(mean(lambda p: p.transpose), cfg.p_transpose)
    assert close(mean(lambda p: p.flip_x), cfg.p_flip)
    assert close(mean(lambda p: p.flip_y), cfg.p_flip)
    assert close(mean(lambda p: p.rotate), cfg.p_rotate)
    assert close(mean(lambda p: p.paper), cfg.p_background)
    assert close(mean(lambda p: p.jpeg_quality is not None), cfg.p_jpeg)
    for b in BRUSHES:
        assert close(mean(lambda p: p.brush == b), 1 / 3)
    angles = {p.angle for p in ps}
    assert angles == set(range(-cfg.max_angle, cfg.max_angle + 1))
    assert all(cfg.tone_min <= p.tone < cfg.tone_max for p in ps)
    assert all(p.tone <= p.paper_tone < cfg.paper_max for p in ps)
    assert {p.texture_sigma for p in ps} == set(range(*cfg.texture_sigma))
    assert {p.turbulence for p in ps} == set(range(*cfg.turbulence))
    assert {p.jpeg_quality for p in ps if p.jpeg_quality} == set(range(*cfg.jpeg_quality))
    assert all(not p.autocontrast and p.brightness is None for p in ps)   # jitter off with background / JPEG


def test_switches():
    off = draws(AugmentConfig(p_rotate=0.0, background=False, jpeg=False, pixel_jitter=True), n=2000)
    assert not any(p.rotate or p.paper or p.jpeg_quality for p in off)
    assert close(np.mean([p.autocontrast for p in off]), 0.5, 2000)
    assert all(0.85 <= p.brightness <= 1.15 for p in off)


def test_config_from_yaml_values():
    cfg = AugmentConfig.from_dict({"background": True, "jpeg": True, "jpeg_quality": [40, 90], "p_rotate": 0})
    assert cfg.jpeg_quality == (40, 90) and cfg.p_rotate == 0.0 and not cfg.pixel_jitter
    assert AugmentConfig.from_dict(cfg.to_dict()) == cfg


def test_draws_reproducible():
    cfg = AugmentConfig(background=True, jpeg=True)
    assert draws(cfg, 5, 200) == draws(cfg, 5, 200)
    assert draws(cfg, 5, 200) != draws(cfg, 6, 200)


@pytest.fixture(scope="module")
def mini_ds(tmp_path_factory):
    """The two regression views with their reference targets (same data as the train regression stage)."""
    data = Path(__file__).parent / "data" / "regression"
    ds = tmp_path_factory.mktemp("ds")
    shutil.copytree(data / "train_png", ds / "png")
    shutil.copytree(data / "targets_svg", ds / "svg")
    for sub in ("keypt", "gt"):
        shutil.copytree(data / "ref" / "targets" / sub, ds / sub)
    return ds


def same(a, b):
    if isinstance(a, (list, tuple)):
        return all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return all(same(a[k], b[k]) for k in a)
    return torch.equal(a, b)


def test_dataset_items_deterministic(mini_ds):
    from techvec.training.dataset import SketchyDataset
    kw = dict(patch_size=128, is_train=False, dist_pt=6, dist_clip=4.5, up_scale=True,
              augment=AugmentConfig(background=True, jpeg=True))
    a = SketchyDataset(mini_ds, seed=3, repeat=4, **kw)
    b = SketchyDataset(mini_ds, seed=3, repeat=4, **kw)
    assert len(a) == 4 * len(a.img_list)
    for k in range(len(a)):
        assert a.params_for(k) == b.params_for(k)
        assert same(a[k], b[k])
    # different rounds of the same image get different draws
    n = len(a.img_list)
    assert a.params_for(0) != a.params_for(n)
