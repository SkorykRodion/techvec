"""
Config of a synthetic dataset: configs/dataprep/<dataset>.yaml, one section per step.

    seed: 0
    views_dir: data/abc_views          # output of `techvec cad`
    splits: {train: data/abc_ds_v3, test: data/abc_ds_v3_test}
    cad: {step_dir: data/abc_raw/step, limit: 1500, ...}
    compose: {size: [384, 640], annotate_p: 0.8, ...}
    raster: {variants: [{width: [1, 10]}, ...]}
    targets: {gt_timeout: 900}

Every step loads the whole file (so a typo anywhere is caught before hours of work), uses its own section and
writes the resolved config next to its output. Light module: imported by the datagen environment as well.
"""
from __future__ import annotations

import argparse
import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

from techvec.config import Config, ConfigError, check, parse_args

PROJECTIONS = ("front", "top", "right", "iso")
REGIMES = ("uniform", "structured", "random")
SPLITS = ("train", "test")


@dataclass(frozen=True)
class CadConfig(Config):
    step_dir: Path                                   # ABC chunk: <model id>/<file>.step
    limit: int = 0                                   # first N models of the shuffled list (0 = all)
    projections: tuple[str, ...] = PROJECTIONS
    max_mb: float = 5.0                              # skip larger STEP files
    faces: tuple[int, int] = (6, 300)                # allowed number of faces of a model
    edges: tuple[int, int] = (6, 600)                # allowed number of visible edges of a view
    timeout: float = 90.0                            # seconds per model; slower models are skipped

    def __post_init__(self):
        check(self.limit >= 0, "limit must be >= 0")
        check(bool(self.projections) and set(self.projections) <= set(PROJECTIONS),
              f"projections must be a non-empty subset of {', '.join(PROJECTIONS)}")
        check(self.max_mb > 0 and self.timeout > 0, "max_mb and timeout must be > 0")
        check(0 <= self.faces[0] <= self.faces[1], "faces must be (min, max)")
        check(0 <= self.edges[0] <= self.edges[1], "edges must be (min, max)")

    def model_files(self, seed: int) -> list[str]:
        """STEP files in processing order: sorted, shuffled with seed, the first `limit`."""
        files = sorted(str(p) for p in Path(self.step_dir).expanduser().glob("*/*.step"))
        random.Random(seed).shuffle(files)
        return files[: self.limit] if self.limit else files


@dataclass(frozen=True)
class ComposeConfig(Config):
    size: tuple[int, int] = (512, 1024)          # long side of the canvas, px
    margin: tuple[float, float] = (0.05, 0.05)   # margin around the view, share of the long side
    min_side: int = 320                          # shortest canvas side, px (> training patch size)
    hidden_p: float = 0.3                        # probability that a view shows its hidden edges
    max_hidden: int = 600                        # views with more hidden edges never show them
    centre_p: float = 0.0                        # probability of centre lines on circles
    annotate_p: float = 0.0                      # probability of dimensions, text, hatching, title block
    max_points: int = 2500                       # drop views whose target has more polyline points
    test_frac: float = 0.1                       # share of models in the test split

    def __post_init__(self):
        check(0 < self.size[0] <= self.size[1], "size must be (min, max) with 0 < min")
        check(0 <= self.margin[0] <= self.margin[1] < 0.5, "margin must be (min, max) within 0..0.5")
        check(self.min_side > 0 and self.min_side % 8 == 0, "min_side must be a positive multiple of 8")
        check(all(0 <= p <= 1 for p in (self.hidden_p, self.centre_p, self.annotate_p, self.test_frac)),
              "hidden_p, centre_p, annotate_p, test_frac must be within 0..1")
        check(self.max_hidden >= 0 and self.max_points > 0, "max_hidden must be >= 0, max_points > 0")


def _range(r, lo=0.0, hi=math.inf):
    return lo <= r[0] <= r[1] <= hi


@dataclass(frozen=True)
class ScanConfig(Config):
    p: float = 0.4                               # share of rasters drawn as scans
    jitter: tuple[float, float] = (0.85, 1.15)   # per-line width factor
    blur: tuple[float, float] = (0.4, 1.1)       # Gaussian radius, px
    gain: tuple[float, float] = (0.7, 1.0)       # ink coverage factor
    noise: tuple[float, float] = (2.0, 10.0)     # noise sigma, 0..255
    ink: tuple[int, int] = (0, 60)               # grey level of the ink

    def __post_init__(self):
        check(0 <= self.p <= 1, "p must be within 0..1")
        check(_range(self.jitter) and _range(self.blur) and _range(self.gain, 0, 1) and _range(self.noise),
              "jitter, blur, gain, noise must be (min, max) ranges, gain within 0..1")
        check(_range(self.ink, 0, 255), "ink must be a (min, max) range within 0..255")


@dataclass(frozen=True)
class StyleConfig(Config):
    regimes: dict[str, float] = field(default_factory=lambda: {"uniform": 0.35, "structured": 0.35, "random": 0.30})
    width: tuple[float, float] = (1.0, 7.0)               # line width range, px
    thin_uniform: tuple[float, float] = (0.45, 0.6)       # thin / outline width, uniform regime
    thin_structured: tuple[float, float] = (0.3, 0.5)     # the same, structured regime
    structured_min: float = 3.0                           # thinnest outline of the structured regime, px
    random_thin_max: float = 2.0                          # widest annotation line of the random regime, px
    density_k: float = 0.6                                # width <= density_k x distance to the nearest line
    dash: tuple[float, float] = (5.0, 9.0)                # dash length / line width (at least 1.5 px)
    gap: tuple[float, float] = (0.3, 0.45)                # gap / dash length
    text_bold_p: float = 0.25                             # text stroke wider than the font (x3 or x5 at 4x scale)
    text_thin_p: float = 0.10                             # text stroke thinner than the font
    scan: ScanConfig = ScanConfig()

    def __post_init__(self):
        check(bool(self.regimes) and set(self.regimes) <= set(REGIMES), f"regimes: keys of {', '.join(REGIMES)}")
        check(all(v >= 0 for v in self.regimes.values()) and sum(self.regimes.values()) > 0,
              "regimes: weights must be >= 0 with a positive sum")
        check(_range(self.width) and self.width[0] > 0, "width must be (min, max) with 0 < min")
        check(_range(self.thin_uniform, 0, 1) and _range(self.thin_structured, 0, 1),
              "thin_uniform, thin_structured must be (min, max) within 0..1")
        check(self.structured_min > 0 and self.random_thin_max > 0 and self.density_k > 0,
              "structured_min, random_thin_max, density_k must be > 0")
        check(_range(self.dash) and self.dash[0] > 0 and _range(self.gap) and self.gap[0] > 0,
              "dash, gap must be (min, max) with 0 < min")
        check(0 <= self.text_bold_p and 0 <= self.text_thin_p and self.text_bold_p + self.text_thin_p <= 1,
              "text_bold_p + text_thin_p must be within 0..1")


@dataclass(frozen=True)
class RasterConfig(Config):
    variants: tuple[StyleConfig, ...] = (StyleConfig(),) * 3   # one raster per entry: png/1/, png/2/, ...
    scale: float = 1.0                               # draw k x larger (geometry and target stay at 1x)
    keep_widths: bool = False                        # with scale: widths, dashes, blur stay in px
    limit: int = 0                                   # first N drawings of each split (0 = all)
    labels_from: dict[str, Path] | None = None       # new rasters for another dataset: its split folders, whose
                                                     # svg/, labels/, keypt/, gt/ are linked, not recomputed

    def __post_init__(self):
        check(len(self.variants) >= 1, "variants must have at least one style")
        check(self.scale > 0 and self.limit >= 0, "scale must be > 0, limit >= 0")
        check(not self.keep_widths or self.scale != 1.0, "keep_widths only makes sense with scale != 1")
        check(self.labels_from is None or set(self.labels_from) <= set(SPLITS),
              f"labels_from: keys of {', '.join(SPLITS)}")


@dataclass(frozen=True)
class TargetsConfig(Config):
    keypt_timeout: float = 180.0                     # seconds per drawing for the key points
    gt_timeout: float = 900.0                        # seconds per drawing for the NDC targets
    mem_gb: float = 3.0                              # memory limit of a worker, GB (0 = none)

    def __post_init__(self):
        check(self.keypt_timeout > 0 and self.gt_timeout > 0, "keypt_timeout, gt_timeout must be > 0")
        check(self.mem_gb >= 0, "mem_gb must be >= 0")


@dataclass(frozen=True)
class DataprepConfig(Config):
    seed: int = 0                                    # model order; every random choice of every step
    views_dir: Path | None = None                    # raw views (`techvec cad`)
    splits: dict[str, Path] | None = None            # dataset folders: {train: ..., test: ...}
    cad: CadConfig | None = None
    compose: ComposeConfig | None = None
    raster: RasterConfig | None = None
    targets: TargetsConfig = TargetsConfig()

    def __post_init__(self):
        check(self.splits is None or (bool(self.splits) and set(self.splits) <= set(SPLITS)),
              f"splits: keys of {', '.join(SPLITS)}")
        if self.raster is not None and self.raster.labels_from is not None:
            check(self.splits is not None and set(self.raster.labels_from) == set(self.splits),
                  "raster.labels_from must name the same splits as splits")

    def need(self, *names):
        """The fields a step needs, or a ConfigError naming the missing ones."""
        missing = [n for n in names if getattr(self, n) is None]
        check(not missing, f"this step needs {', '.join(missing)} in the config")
        return self


def load(description: str, need: tuple[str, ...] = (), overwrite=False) -> tuple[DataprepConfig, argparse.Namespace]:
    """Command line of a dataprep step: CONFIG [--workers N] [--overwrite] [--set section.key=value ...]."""
    def add_arguments(ap):
        ap.add_argument("--workers", type=int, default=0, help="parallel processes (default: CPUs - 2)")
        if overwrite:
            ap.add_argument("--overwrite", action="store_true", help="replace this step's output if it exists")

    cfg, args = parse_args(DataprepConfig, description, add_arguments)
    try:
        return cfg.need(*need), args
    except ConfigError as e:
        raise SystemExit(f"{args.config}: {e}") from None


def workers(args) -> int:
    return args.workers or max(1, (os.cpu_count() or 2) - 2)
