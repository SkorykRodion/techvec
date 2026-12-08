"""
Primitives + a concrete style -> RGBA raster (black lines, ink coverage in the alpha channel, as DeepSketch reads
it) and, for drawings with annotations, the annotation label map (dataset.ann.AnnLabel).

Deterministic: every random choice (widths, dashes, scan degradation, text weight) is already in the RasterStyle,
made by dataprep.style.sample_style. The same style gives the same pixels.
Lines are drawn SUPERSAMPLE x larger and shrunk with Lanczos, so thin lines keep their coverage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from techvec.dataset.ann import AnnLabel
from techvec.render.patterns import pattern_polyline
from techvec.render.text import TextItem, font_path, render_text

SUPERSAMPLE = 4
BACKGROUND_ALPHA = 255     # DeepSketch reserves alpha 255 for the area uncovered by rotation: ink stays <= 254


@dataclass(frozen=True)
class LineStyle:
    width: float                               # px of the drawing (scale 1)
    dash: tuple[float, ...] | None = None      # pattern [dash, gap, (dot, gap)] in px; None = continuous
    phase: float = 0.0                         # pattern offset at the first point, px


@dataclass(frozen=True)
class ScanStyle:
    blur: float          # Gaussian blur radius, px
    gain: float          # ink coverage multiplier (pale ink < 1)
    noise_seed: int
    noise_sigma: float   # additive noise on the coverage, 0..255 scale
    ink: int             # grey level of the ink, 0 = black


@dataclass(frozen=True)
class RasterStyle:
    lines: tuple[LineStyle, ...]               # one per primitive, in order
    scan: ScanStyle | None = None              # None = clean lines
    text_morph: int = 0                        # text stroke: 3 / 5 thicker (max filter), -3 thinner, 0 as the font


def rasterize(prims, w, h, style: RasterStyle, annotations=None, scale=1.0, keep_widths=False):
    """prims: primitives with "pts" in px; annotations: {"texts": [...], "arrows": [...]} (labels format) or None.
    Returns (RGBA image, label map or None)."""
    if annotations is not None and scale != 1.0:
        raise ValueError("scale != 1 is not supported with annotations")
    if len(style.lines) != len(prims):
        raise ValueError(f"style has {len(style.lines)} lines for {len(prims)} primitives")
    ss = SUPERSAMPLE
    ws, hs = int(round(w * scale)), int(round(h * scale))
    k = ss * scale                                         # drawing px -> canvas px
    kw, ws_k = (ss, 1.0) if keep_widths else (k, scale)    # the same for widths and dashes; for blur
    canvas = Image.new("L", (ws * ss, hs * ss), 0)
    draw = ImageDraw.Draw(canvas)
    for pr, ls in zip(prims, style.lines):
        W = max(1, int(round(ls.width * kw)))
        pts = [(x * k, y * k) for x, y in pr["pts"]]
        pieces = [pts]
        if ls.dash:
            pieces = pattern_polyline(pts, [d * kw for d in ls.dash], ls.phase * ss * ws_k)
        r = W / 2
        for piece in pieces:
            draw.line(piece, fill=255, width=W, joint="curve")
            for x, y in (piece[0], piece[-1]):             # round caps
                draw.ellipse((x - r, y - r, x + r, y + r), fill=255)
    label = None
    if annotations is not None:
        label = _draw_annotations(canvas, annotations, w, h, ss, style.text_morph)
    alpha = canvas.resize((ws, hs), Image.LANCZOS)
    ink = 0
    if style.scan is not None:
        sc = style.scan
        alpha = alpha.filter(ImageFilter.GaussianBlur(sc.blur * ws_k))
        a = np.asarray(alpha, dtype=np.float32)
        a *= sc.gain
        a += np.random.default_rng(sc.noise_seed).normal(0, sc.noise_sigma, a.shape)
        alpha = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        ink = sc.ink
    rgba = np.zeros((hs, ws, 4), np.uint8)
    rgba[..., :3] = ink
    rgba[..., 3] = np.minimum(np.asarray(alpha), BACKGROUND_ALPHA - 1)
    return Image.fromarray(rgba, "RGBA"), label


def _draw_annotations(canvas, ann, w, h, ss, text_morph):
    """Arrowheads and text onto the ss x line canvas (in place) -> label map at 1x (from the clean coverage)."""
    line_only = np.asarray(canvas.resize((w, h), Image.LANCZOS))
    acan = Image.new("L", canvas.size, 0)
    ad = ImageDraw.Draw(acan)
    for poly in ann.get("arrows", []):
        ad.polygon([(x * ss, y * ss) for x, y in poly], fill=255)
    tcan = Image.new("L", canvas.size, 0)
    for t in ann.get("texts", []):
        item = t if isinstance(t, TextItem) else TextItem(t["text"], font_path(t["font"]), t["cap"],
                                                          tuple(t["center"]), t["angle"], t["kind"], t["width"])
        im, (x0, y0) = render_text(item, ss)
        tcan.paste(255, (x0, y0), im)
    if text_morph > 0:                             # pen wider than the font's stroke
        tcan = tcan.filter(ImageFilter.MaxFilter(text_morph))
    elif text_morph < 0:
        tcan = tcan.filter(ImageFilter.MinFilter(-text_morph))
    ink = np.maximum(np.asarray(acan), np.asarray(tcan))
    canvas.paste(Image.fromarray(np.maximum(np.asarray(canvas), ink)))
    t1 = np.asarray(tcan.resize((w, h), Image.LANCZOS))
    a1 = np.asarray(acan.resize((w, h), Image.LANCZOS))
    label = np.zeros((h, w), np.uint8)
    label[a1 > 96] = AnnLabel.ARROW
    txt = t1 > 96
    on_line = line_only > 64
    label[txt & ~on_line] = AnnLabel.TEXT
    label[txt & on_line] = AnnLabel.TEXT_ON_LINE
    return label
