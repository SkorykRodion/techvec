"""
Polylines -> geometric primitives (line / circular arc / cubic Bezier / full circle).

  pieces, stats = fit_polylines(polylines, ink, frame, FitConfig())

`polylines` are in SVG user units; `frame = (x0, y0, s)` maps them to pixels of the input raster
(pixel = (point - (x0, y0)) / s), `ink` is that raster's boolean ink mask (or None). All tolerances in
FitConfig are in input-raster pixels and are scaled by s internally.

Steps (details in stroke_graph.py and primitives.py):
  1. stroke graph: merge coincident end points, join polylines through valence-2 nodes
  2. double contours: two strokes with solid ink between them -> one centre line
  3. corners: cut where the turn over a short window spikes compared to its neighbours
  4. hierarchical fit per piece: line / arc / Bezier with fixed ends, min BIC among those within tol,
     otherwise split at the farthest point from the chord and recurse
  5. merge neighbouring pieces that one primitive describes; closed stroke on a circle -> full circle
  6. snap almost horizontal / vertical lines, refit neighbours

Result: one list per stroke, either [("circle", model)] or [(model, points), ...] where model["type"] is
"L", "A" or "C"; io.svg.primitives_to_svg / io.dxf write it out.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from techvec.config import Config
from techvec.geometry.primitives import Fitter, fit_circle_free, resample
from techvec.geometry.stroke_graph import build_strokes, find_corners, merge_double, snap_hv


@dataclass(frozen=True)
class FitConfig(Config):
    tol: float = 1.25          # max deviation of a primitive from the points, px
    sigma: float = 0.5         # noise level for BIC, px
    step: float = 1.0          # resampling step, px
    min_len: float = 3.0       # shorter pieces are plain lines, px
    node_eps: float = 1.5      # end points closer than this are one node, px
    corner_w: float = 4.0      # half window for corner detection, px
    corner_deg: float = 50.0   # min turn of a corner, degrees
    corner_ratio: float = 2.5  # corner turn must exceed neighbouring windows this many times
    double: bool = True        # merge double contours of thick lines
    dup_sep: float = 10.0      # max distance between the two edges of a thick line, px
    dark_frac: float = 0.85    # share of ink pixels between them
    ink_thr: int = 128         # ink threshold on the input raster (0..255)
    merge: bool = True         # merge neighbouring pieces
    relax: float = 8.0         # relaxation radius for boundaries between primitives, px (0 = off)
    snap_deg: float = 2.0      # snap to H/V within this many degrees (0 = off)
    snap_move: float = 1.5     # max node shift when snapping, px
    select: str = "bic"        # model choice: "bic", or "simplest" within tol (ablation)


def ink_mask(image, ink_thr=128):
    """PIL image -> boolean ink mask (dark pixels). Lines stored in the alpha channel are put on white first."""
    from techvec.io.image import to_gray
    return np.asarray(to_gray(image)) < ink_thr


def fit_polylines(polys, ink, frame, cfg: FitConfig, merged_out: dict | None = None):
    """Returns (pieces per stroke, stats dict). merged_out (dict) gets "removed" (points of the double contours that
    were merged) and "strokes" (what is left), for energy.merged_field."""
    x0, y0, s = frame
    c = cfg
    step = c.step * s

    def to_img(p):
        return np.stack([(p[:, 0] - x0) / s, (p[:, 1] - y0) / s], 1)

    strokes = build_strokes(polys, c.node_eps * s)
    n_strokes0 = len(strokes)
    merged = 0
    if c.double:
        removed = [] if merged_out is not None else None
        strokes, merged = merge_double(strokes, ink, to_img, c.dup_sep * s, c.dark_frac, step, removed)
        if merged_out is not None:
            merged_out["removed"] = np.concatenate(removed) if removed else np.zeros((0, 2))
            merged_out["strokes"] = [p for p, _ in strokes]
    fitter = Fitter(tol=c.tol * s, step=step, sigma=c.sigma * s, min_len=c.min_len * s, select=c.select)
    w = max(2, int(round(c.corner_w / c.step)))
    all_pieces = []
    for pts, closed in strokes:
        P = resample(pts, step)
        if len(P) < 2:
            continue
        if closed and len(P) >= 12:
            circ = fit_circle_free(P)
            if circ is not None and circ["d"].max() <= fitter.tol:
                all_pieces.append([("circle", circ)])
                continue
        cuts = find_corners(P, w, c.corner_deg, c.corner_ratio)
        if closed and not cuts:   # closed, not a circle: cut at the point farthest from the start
            cuts = [int(np.argmax(np.linalg.norm(P - P[0], axis=1)))]
        all_pieces.append(fitter.fit_stroke(P, cuts, merge=c.merge, relax_r=int(round(c.relax / c.step))))
    n_snap = 0
    if c.snap_deg > 0:
        normal = [p for p in all_pieces if not is_circle(p)]
        circ = [p for p in all_pieces if is_circle(p)]
        normal, n_snap = snap_hv(normal, c.snap_deg, c.snap_move * s, fitter)
        all_pieces = normal + circ
    counts = {"L": 0, "A": 0, "C": 0, "circle": 0}
    for pieces in all_pieces:
        if is_circle(pieces):
            counts["circle"] += 1
        else:
            for m, _ in pieces:
                counts[m["type"]] += 1
    stats = {"in_paths": len(polys), "in_segs": sum(len(p) - 1 for p in polys), "strokes": n_strokes0,
             "double_merged": merged, "paths": len(all_pieces), "prims": sum(counts.values()),
             "lines": counts["L"], "arcs": counts["A"], "cubics": counts["C"], "circles": counts["circle"],
             "snapped": n_snap}
    return all_pieces, stats


def is_circle(pieces):
    return len(pieces) == 1 and pieces[0][0] == "circle"
