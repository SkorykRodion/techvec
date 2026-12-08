"""
Raster style of one variant of a drawing: StyleConfig (ranges, from the dataset YAML) + random draws -> a concrete
render.raster.RasterStyle and a record of what was drawn (styles/<v>/<name>.json).

Line width:
  uniform     all lines one width, log-uniform in `width`; thin lines (dashed, annotation) x thin_uniform
  structured  ISO 128: outline thick in [max(structured_min, width min), width max], thin lines x thin_structured
  random      each line its own width in `width` (annotation lines at most random_thin_max)
Every line is also capped at density_k x its distance to the nearest other line (render.spacing), so close parallel
lines (fillets, thin walls) do not merge while the rest of the drawing stays thick.

Quality: clean lines, or with probability scan.p a scan: per-line width jitter, blur, pale / grey ink, noise.
"""
from __future__ import annotations

import math
import random

import numpy as np

from techvec.dataprep.config import REGIMES, ScanConfig, StyleConfig
from techvec.render.raster import SUPERSAMPLE, LineStyle, RasterStyle, ScanStyle
from techvec.render.spacing import line_spacing

THIN_ROLES = ("dimension", "extension", "leader", "hatch", "arrow", "frame")   # drawn as thin lines (ISO 128)
MIN_WIDTH = 0.8            # px: thinner lines vanish after anti-aliasing


def _log_uniform(rng, lo, hi):
    lo, hi = max(lo, 1e-3), max(hi, lo)
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def _line_style(line_type: str, lw: float, dash_k: float, gap_k: float, rng: random.Random) -> LineStyle:
    """Width -> LineStyle with the dash pattern of its line type; the pattern phase is random."""
    if line_type == "dashdot":                     # centre line: long dash, gap, dot, gap
        dl = 2.0 * dash_k * max(lw, 1.5)
        gl = dl * gap_k * 0.5
        return LineStyle(lw, (dl, gl, max(lw, 1.0) * 0.5, gl), rng.uniform(0, dl * SUPERSAMPLE) / SUPERSAMPLE)
    if line_type == "dashed":
        dl = dash_k * max(lw, 1.5)
        return LineStyle(lw, (dl, dl * gap_k), rng.uniform(0, dl * SUPERSAMPLE) / SUPERSAMPLE)
    return LineStyle(lw)


def _text_morph(cfg: StyleConfig, rng: random.Random) -> int:
    r = rng.random()
    if r < cfg.text_bold_p:
        return rng.choice([3, 5])
    if r < cfg.text_bold_p + cfg.text_thin_p:
        return -3
    return 0


def _scan_style(cfg: ScanConfig, rng: random.Random) -> ScanStyle:
    blur = rng.uniform(*cfg.blur)
    gain = rng.uniform(*cfg.gain)
    noise_seed = rng.randrange(1 << 30)
    sigma = rng.uniform(*cfg.noise)
    return ScanStyle(blur, gain, noise_seed, sigma, rng.randint(*cfg.ink))


def sample_style(prims, cfg: StyleConfig, rng: random.Random, spacing=None, has_text=False):
    """Random draws for one raster of a drawing -> (RasterStyle, record for styles/<v>/<name>.json).
    prims: the drawn primitives (labels format, px); spacing: render.spacing.line_spacing(prims), computed once per
    drawing when several variants are drawn."""
    if spacing is None:
        spacing = line_spacing(prims)
    spacing = np.asarray(spacing, float)
    cap = np.maximum(cfg.density_k * spacing, MIN_WIDTH)
    w_min, w_max = cfg.width
    names = [r for r in REGIMES if r in cfg.regimes]
    regime = rng.choices(names, [cfg.regimes[r] for r in names])[0]
    scan = rng.random() < cfg.scan.p
    if regime == "uniform":
        base = _log_uniform(rng, w_min, w_max)
        thin = rng.uniform(*cfg.thin_uniform)
    elif regime == "structured":
        base = _log_uniform(rng, min(cfg.structured_min, w_max), w_max)
        thin = rng.uniform(*cfg.thin_structured)
    else:
        base, thin = None, 1.0
    dash_k = rng.uniform(*cfg.dash)
    gap_k = rng.uniform(*cfg.gap)

    lines, n_capped = [], 0
    for pi, pr in enumerate(prims):
        line_type = pr.get("line_type", "continuous" if pr.get("visible", True) else "dashed")
        dashed = line_type in ("dashed", "dashdot")
        thin_line = dashed or pr.get("role") in THIN_ROLES
        if regime == "random":
            lw = _log_uniform(rng, w_min, min(w_max, cfg.random_thin_max) if thin_line and pr.get("role") else w_max)
        else:
            lw = base * (thin if thin_line else 1.0)
        if scan:
            lw *= rng.uniform(*cfg.scan.jitter)
        if lw > cap[pi]:
            lw = cap[pi]
            n_capped += 1
        lines.append(_line_style(line_type, max(lw, MIN_WIDTH), dash_k, gap_k, rng))

    # drawn after the lines, text first: the order of random draws is part of the dataset
    text_morph = _text_morph(cfg, rng) if has_text else 0
    style = RasterStyle(tuple(lines), _scan_style(cfg.scan, rng) if scan else None, text_morph)
    finite = spacing[np.isfinite(spacing)]
    drawn = [{"width": round(ls.width, 3), "dash": [round(d, 3) for d in ls.dash] if ls.dash else None}
             for ls in lines]
    record = {"regime": regime, "quality": "scan" if scan else "clean", "w_max": round(w_max, 3),
              "base": round(base, 3) if base else None,
              "capped_frac": round(n_capped / max(len(prims), 1), 3),
              "spacing_min": round(float(finite.min()), 3) if len(finite) else None,
              "widths_median": round(float(np.median([d["width"] for d in drawn])), 3) if drawn else None,
              "lines": drawn}
    if has_text:
        record["text_stroke"] = text_morph
    return style, record
