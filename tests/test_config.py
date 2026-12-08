"""YAML -> frozen dataclass loading (techvec.config) and the dataset contract helpers."""
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from techvec.config import Config, ConfigError, check
from techvec.dataset.ann import AnnLabel
from techvec.dataset.layout import DatasetLayout, drawing_name


@dataclasses.dataclass(frozen=True)
class Inner(Config):
    lr: float = 1e-4
    width: tuple[float, float] = (1.0, 7.0)

    def __post_init__(self):
        check(0 < self.width[0] <= self.width[1], "width must be (min, max), 0 < min <= max")


@dataclasses.dataclass(frozen=True)
class Outer(Config):
    out: Path
    seed: int = 0
    name: str | None = None
    weights: dict[str, float] = dataclasses.field(default_factory=dict)
    inner: Inner = Inner()


def write(tmp_path, text):
    p = tmp_path / "c.yaml"
    p.write_text(text)
    return p


def test_types_follow_the_fields(tmp_path):
    cfg = Outer.from_yaml(write(tmp_path, "out: data/x\ninner:\n  lr: 1e-5\n  width: [2, 3]\nweights: {a: 1}\n"))
    assert cfg.out == Path("data/x")
    assert cfg.inner.lr == 1e-5 and isinstance(cfg.inner.lr, float)       # YAML alone gives the string '1e-5'
    assert cfg.inner.width == (2.0, 3.0)
    assert cfg.weights == {"a": 1.0} and cfg.name is None


def test_overrides(tmp_path):
    cfg = Outer.from_yaml(write(tmp_path, "out: x\n"), overrides=["inner.width=[1, 10]", "seed=3", "name=v3"])
    assert cfg.inner.width == (1.0, 10.0) and cfg.seed == 3 and cfg.name == "v3"


def test_unknown_key_names_the_closest(tmp_path):
    with pytest.raises(ConfigError, match=r"inner\.widht: unknown key \(did you mean width\?\)"):
        Outer.from_yaml(write(tmp_path, "out: x\ninner: {widht: [1, 2]}\n"))


def test_checks_and_types_report_the_key(tmp_path):
    with pytest.raises(ConfigError, match=r"inner: width must be"):
        Outer.from_yaml(write(tmp_path, "out: x\ninner: {width: [5, 1]}\n"))
    with pytest.raises(ConfigError, match=r"seed: expected an integer"):
        Outer.from_yaml(write(tmp_path, "out: x\nseed: 1.5\n"))
    with pytest.raises(ConfigError, match=r"inner\.width: expected 2 values"):
        Outer.from_yaml(write(tmp_path, "out: x\ninner: {width: [1, 2, 3]}\n"))
    with pytest.raises(ConfigError, match=r"missing out"):
        Outer.from_yaml(write(tmp_path, "seed: 1\n"))


def test_frozen():
    cfg = Outer(out=Path("x"))
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.seed = 1


def test_ann_label_with_numpy():
    lab = np.zeros((2, 2), np.uint8)
    lab[0, 0] = AnnLabel.TEXT
    lab[1, 1] = AnnLabel.TEXT_ON_LINE
    assert (lab == AnnLabel.TEXT).sum() == 1 and lab.dtype == np.uint8 and lab[1, 1] == 3


def test_layout():
    ds = DatasetLayout(Path("d"))
    name = drawing_name("00000020", "front")
    assert ds.png(2, name) == Path("d/png/2/00000020_front.png")
    assert ds.labels(name) == Path("d/labels/00000020_front.json")
