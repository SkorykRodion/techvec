"""Settings of the networks part of vectorization (Vectorizer): which models, at what resolution, which post-processing."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from techvec.config import Config, check

TILE_AUTO = -1           # tiles of AUTO_TILE px when the image is larger than one tile with its margins
AUTO_TILE = 512
TEXT_MODES = ("none", "heuristic", "head", "head_image")


@dataclass(frozen=True)
class InferenceConfig(Config):
    udf: Path = Path("weights/deepsketch/udf_light.pth")     # S1: distance field + key points
    ndc: Path = Path("weights/deepsketch/ndc_light.pth")     # S2: field -> line segments
    text_udf: Path | None = None   # S1 whose text head finds the text (text head / head_image); default: udf
    device: str = "cuda"
    resize_to: int = 1024      # down-scale so that the long side is at most this (0 = never)
    tile: int = TILE_AUTO      # networks in tiles of this many input px; TILE_AUTO = only images larger than one
                               # tile with its margins; 0 = whole image at once (same result, more GPU memory)
    tile_margin: int = 64      # context around each tile, input px (multiple of 8); only the core is kept
    refine_edges: bool = True  # refine NDC edge maps before tracing lines
    rdp: bool = True           # Ramer-Douglas-Peucker simplification of strokes
    rdp_eps: float = 0.4
    down_rate: int = 8         # NDC down-sampling ratio inside topology repair (even)
    skip_len: int = 4          # drop strokes with fewer segments
    usm_thr: float = 0.5       # threshold on the under-sampled-region field
    text: Literal["none", "heuristic", "head", "head_image"] = "none"
                               # heuristic: rule-based (inference.text) on the image; head: S1 text head, text
                               # cells of the field set to "far"; head_image: text pixels painted white, S1 again
    text_thr: float = 0.5      # text head: probability above which a cell is text
    stroke_seed: int = 0       # start points of the stroke-grouping traversal (ablation)

    def __post_init__(self):
        check(self.resize_to >= 0 and self.skip_len >= 0, "resize_to, skip_len must be >= 0")
        check(self.tile >= TILE_AUTO and self.tile_margin >= 0 and self.tile_margin % 8 == 0,
              "tile must be -1 (auto), 0 or a size; tile_margin a multiple of 8")
        check(self.down_rate > 0 and self.down_rate % 2 == 0, "down_rate must be even")
        check(0 < self.text_thr < 1 and 0 < self.usm_thr, "text_thr must be within 0..1, usm_thr > 0")
