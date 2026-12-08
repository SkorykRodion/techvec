"""
Image -> editable vector drawing in one pass, everything in memory:

    Vectorizer (UDF + NDC networks, topology repair, stroke grouping)  ->  geometry.fit (primitives, level 1)
      [-> geometry.energy.refine (level 2: primitives fitted to the distance field, level2=EnergyConfig())]
      [-> geometry.dashes + geometry.linetype (line types, linetypes=True)]

    vec = Vectorizer(InferenceConfig(udf=...))
    drawing = vectorize_image("drawing.png", vec)
    drawing.svg            # primitives (M/L/A/C), the same as lines through files + `techvec fit`
    drawing.pieces         # primitives per stroke (geometry.fit format)
    drawing.save_dxf("drawing.dxf")

`techvec vectorize CONFIG INPUT OUTPUT` (configs/vectorize/*.yaml): an image or a folder -> OUTPUT/<name>.svg.
With fit: null the result is the strokes of the networks (polylines), without primitives. `techvec run` does the
same for a test set into a run folder (runs.py); the web service calls vectorize_image.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from PIL import Image

from techvec.config import Config, check, parse_args, save_config
from techvec.geometry.energy import EnergyConfig
from techvec.geometry.fit import FitConfig, fit_polylines, ink_mask
from techvec.inference.config import InferenceConfig
from techvec.inference.predictor import Vectorization, Vectorizer
from techvec.io.dxf import primitives_to_dxf
from techvec.io.image import image_files
from techvec.io.svg import paths_to_polylines, primitives_to_svg, write_strokes_svg


@dataclass(frozen=True)
class OutputConfig(Config):
    lines: bool = False        # with fit: also the strokes before fitting, lines/<name>.svg
    dxf: bool = False          # with fit: also <name>.dxf next to the SVG
    dxf_scale: float = 1.0     # DXF units per output SVG unit (e.g. mm per px)
    dxf_bezier: Literal["spline", "polyline"] = "spline"   # Bezier pieces as exact SPLINE or as LWPOLYLINE
    debug: bool = False        # intermediate results: debug/<name>_raw.svg, _refine.svg, _strokes.svg, .png, _usm.png


@dataclass(frozen=True)
class VectorizeConfig(Config):
    inference: InferenceConfig = InferenceConfig()
    fit: FitConfig | None = FitConfig()        # null: the strokes of the networks are the result
    level2: EnergyConfig | None = None         # primitives refined against the distance field (geometry.energy)
    linetypes: bool = False                    # continuous / dashed / dash-dot per primitive (SVG dasharray, DXF)
    outputs: OutputConfig = OutputConfig()

    def __post_init__(self):
        check(self.fit is not None or (self.level2 is None and not self.linetypes
                                       and not self.outputs.lines and not self.outputs.dxf),
              "level2, linetypes, outputs.lines and outputs.dxf need fit")


@dataclass
class Drawing:
    name: str
    vectorization: Vectorization       # network + stroke stage result (strokes = polylines)
    pieces: list                       # fitted primitives per stroke (geometry.fit format)
    fit_stats: dict
    svg: str                           # primitives as SVG text
    timings: dict = field(default_factory=dict)
    linetypes: list = None             # geometry.linetype.LineType per piece (same nesting), if requested
    px: float = 1.0                    # canvas units per pixel of the original image
    merged: dict = field(default_factory=dict)   # double contours merged at level 1 (fit_polylines merged_out)

    def save_dxf(self, path, scale=1.0, bezier="spline"):
        """Lines / arcs / circles / splines; y flipped to DXF orientation, coordinates times `scale`."""
        v = self.vectorization
        boxes = None
        if v.text_boxes:                                # network input px -> canvas units (2x)
            k = 2.0                                     # canvas = 2x network input
            boxes = [tuple(c * k for c in b) for b in v.text_boxes]
        return primitives_to_dxf(self.pieces, v.canvas_size[0], path, scale=scale, bezier=bezier,
                                 linetypes=self.linetypes, px=self.px, text_boxes=boxes)


def ink_frame(pil, v: Vectorization):
    """-> (s, image) with canvas coordinates = s * image pixels on both axes, for reading ink under primitives.
    s is the resize factor (x2), not canvas / image width: the crop to a multiple of 8 would make that up to 1 %
    too small, several px off at the far edge of a drawing. Resizing to integer sizes scales x and y slightly
    differently; the image is stretched vertically by that ratio (< 0.2 %)."""
    sy, sx = v.scale
    if abs(sy / sx - 1) > 1e-6:
        pil = pil.resize((pil.width, max(1, round(pil.height * sy / sx))), Image.BICUBIC)
    return sx, pil


def vectorize_image(image, vectorizer: Vectorizer, fit_cfg: FitConfig | None = None, name=None,
                    linetypes=False, level2: EnergyConfig | None = None) -> Drawing:
    """image: path or PIL image. Primitives are fitted in the output canvas (2x network input) like `techvec fit`
    does on the strokes SVG; tolerances are in pixels of the original image. linetypes: classify every piece
    as continuous / dashed / dash-dot from the ink along it (geometry.linetype) and draw / export it so.
    level2: an EnergyConfig -> level 2 (geometry.energy) on the level-1 result before line types."""
    fit_cfg = fit_cfg or FitConfig()
    pil = Image.open(image) if isinstance(image, (str, os.PathLike)) else image
    if name is None:
        name = Path(image).stem if isinstance(image, (str, os.PathLike)) else "image"
    res = vectorizer(pil, name)
    t0 = time.time()
    h, w = res.canvas_size
    s, ink_img = ink_frame(pil, res)                 # canvas units per pixel of the original image
    polys = paths_to_polylines(res.strokes, fit_cfg.step * s)
    merged = {}
    pieces, stats = fit_polylines(polys, ink_mask(ink_img, fit_cfg.ink_thr), (0.0, 0.0, s), fit_cfg, merged)
    if level2 is not None:
        from techvec.geometry.energy import DistanceField, merged_field
        from techvec.geometry.energy import refine as refine_graph
        from techvec.geometry.prim_graph import PrimGraph
        t1 = time.time()
        u = res.distance
        if level2.merged_field and len(merged.get("removed", ())):
            u = merged_field(u, res.distance_clip, merged["removed"], merged["strokes"], s)
        field = DistanceField(u, res.distance_clip)
        g, stats["level2"] = refine_graph(PrimGraph.from_pieces(pieces), field, level2, s)
        pieces = g.to_pieces()
        stats["level2"]["seconds"] = time.time() - t1
    lts = None
    if linetypes:
        from techvec.geometry.dashes import bridge_dashes
        from techvec.geometry.linetype import classify_pieces, ink_from_image
        ink = ink_from_image(ink_img)
        # dashes the networks left as separate strokes -> one primitive each, then classify everything else
        pieces, fixed, stats["dashes"] = bridge_dashes(pieces, ink, s, fit_cfg.tol)
        pieces, lts = classify_pieces(pieces, ink, s, r=fit_cfg.tol + 1.0, known=fixed)
    svg = primitives_to_svg(pieces, str(w), str(h), (0.0, 0.0, float(w), float(h)), s, linetypes=lts, px=s)
    timings = {**res.timings, "fit": time.time() - t0}
    timings["total"] = res.timings["total"] + timings["fit"]
    return Drawing(name=name, vectorization=res, pieces=pieces, fit_stats=stats, svg=svg, timings=timings,
                   linetypes=lts, px=s, merged=merged)


def vectorize_file(vec: Vectorizer, cfg: VectorizeConfig, image: Path) -> Drawing | Vectorization:
    """One image file with the settings of cfg: a Drawing (primitives), or a Vectorization with fit: null."""
    if cfg.fit is None:
        return vec(str(image), image.stem)
    return vectorize_image(image, vec, cfg.fit, linetypes=cfg.linetypes, level2=cfg.level2)


def save_result(result: Drawing | Vectorization, outputs: OutputConfig, svg: Path, lines: Path, debug: Path):
    """Write the result of one image: svg (primitives or strokes), and as outputs says the strokes before fitting
    (lines), DXF next to svg, intermediate results into the folder debug."""
    svg.parent.mkdir(parents=True, exist_ok=True)
    v = result if isinstance(result, Vectorization) else result.vectorization
    if isinstance(result, Vectorization):
        write_strokes_svg(result.strokes, result.canvas_size, svg)
    else:
        svg.write_text(result.svg)
        if outputs.dxf:
            result.save_dxf(str(svg.with_suffix(".dxf")), outputs.dxf_scale, outputs.dxf_bezier)
        if outputs.lines:
            lines.parent.mkdir(parents=True, exist_ok=True)
            write_strokes_svg(v.strokes, v.canvas_size, lines)
    if outputs.debug:
        from techvec.vis import save_debug_files
        save_debug_files(v, debug, svg.stem)


def result_stats(result: Drawing | Vectorization) -> dict:
    """Counts and seconds of one result, a row of stats.csv."""
    if isinstance(result, Vectorization):
        return {"paths": len(result.strokes), "sec": round(result.timings["total"], 2)}
    level1 = {k: v for k, v in result.fit_stats.items() if isinstance(v, (int, float))}   # as fit_stats.csv
    return {**level1, "sec": round(result.timings["total"], 2)}


def describe(name: str, result: Drawing | Vectorization) -> str:
    if isinstance(result, Vectorization):
        return f"{name}: {len(result.strokes)} strokes, {result.timings['total']:.1f} s"
    st, c = result.fit_stats, count_primitives(result.pieces)
    extra = f" (level 1: {st['prims']})" if "level2" in st else ""
    return (f"{name}: {st['in_segs']} segments -> {sum(c.values())} primitives{extra} "
            f"(lines {c['L']}, arcs {c['A']}, circles {c['circle']}, Bezier {c['C']}), {result.timings['total']:.1f} s")


def main():
    def add_arguments(ap):
        ap.add_argument("input", type=Path, help="image file or folder")
        ap.add_argument("output", type=Path, help="output folder: <name>.svg")

    cfg, args = parse_args(VectorizeConfig, __doc__, add_arguments)
    files = [args.input] if args.input.is_file() else image_files(args.input)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    save_config(out, cfg)
    vec = Vectorizer(cfg.inference)
    failed = []
    for f in files:
        try:
            result = vectorize_file(vec, cfg, f)
        except Exception as e:  # one bad file (truncated, not an image) must not stop the batch
            failed.append(f.name)
            print(f"{f.name}: ERROR {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            continue
        save_result(result, cfg.outputs, out / f"{f.stem}.svg", out / "lines" / f"{f.stem}.svg", out / "debug")
        print(describe(f.stem, result), flush=True)
    if failed:
        print(f"{len(failed)} of {len(files)} images failed: " + ", ".join(failed), file=sys.stderr)
        sys.exit(1)


def count_primitives(all_pieces):
    from techvec.geometry.fit import is_circle
    c = {"L": 0, "A": 0, "C": 0, "circle": 0}
    for pieces in all_pieces:
        if is_circle(pieces):
            c["circle"] += 1
        else:
            for m, _ in pieces:
                c[m["type"]] += 1
    return c
