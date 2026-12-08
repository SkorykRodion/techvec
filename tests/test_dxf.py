"""DXF export: every entity is exactly its fitted primitive (CPU only, no weights needed).
The SVG export rounds to 0.01 and is the less precise of the two, so the reference is the model geometry."""
from pathlib import Path

import ezdxf
import numpy as np
import pytest
from ezdxf import path as dxfpath
from PIL import Image
from scipy.spatial import cKDTree

from techvec.geometry.fit import FitConfig, fit_polylines, ink_mask
from techvec.io.dxf import primitives_to_dxf
from techvec.geometry.primitives import arc_samples, bez
from techvec.io.svg import read_polylines, svg_frame

DATA = Path(__file__).parent / "data" / "regression"
NAMES = sorted(p.stem for p in (DATA / "ref" / "predict").glob("*.svg"))


def fitted(name):
    svg = DATA / "ref" / "predict" / f"{name}.svg"
    width, height, (x0, y0, vw, vh) = svg_frame(svg)
    im = Image.open(DATA / "images" / f"{name}.png")
    s = vw / im.size[0]
    cfg = FitConfig()
    pieces, stats = fit_polylines(read_polylines(svg, cfg.step * s), ink_mask(im, cfg.ink_thr), (x0, y0, s), cfg)
    return pieces, stats, (width, height, (x0, y0, vw, vh), s)


def exact_samples(pieces, height, step=0.02):
    """Each primitive sampled every ~`step` from its model (no rounding), y flipped like the DXF, in writing order."""
    out = []
    flip = lambda q: np.stack([q[:, 0], height - q[:, 1]], 1)
    k = lambda length: max(100, int(length / step) + 1)
    for pcs in pieces:
        if pcs[0][0] == "circle":
            m = pcs[0][1]
            out.append(flip(arc_samples(m["c"], m["r"], 0.0, 2 * np.pi, k(2 * np.pi * m["r"]))))
            continue
        for m, P in pcs:
            if m["type"] == "L":
                q = P[0] + (P[-1] - P[0]) * np.linspace(0, 1, k(np.linalg.norm(P[-1] - P[0])))[:, None]
            elif m["type"] == "A":
                q = arc_samples(m["c"], m["r"], m["a0"], m["span"], k(abs(m["span"]) * m["r"]))
            else:   # control polygon length bounds the curve length
                q = bez(m["ctrl"], np.linspace(0, 1, k(np.linalg.norm(np.diff(m["ctrl"], axis=0), axis=1).sum())))
            out.append(flip(q))
    return out


def entity_points(e, step=0.02):
    """Points of a DXF entity every ~`step`. ARC / CIRCLE from their stored centre, radius and angles
    (ezdxf.path would approximate them by Bezier curves, ~3e-4 * r off); others flattened (tolerance 0.001)."""
    if e.dxftype() in ("ARC", "CIRCLE"):
        c, r = e.dxf.center, e.dxf.radius
        a0, a1 = (np.radians(e.dxf.start_angle), np.radians(e.dxf.end_angle)) if e.dxftype() == "ARC" else (0, 2 * np.pi)
        span = (a1 - a0) % (2 * np.pi) or 2 * np.pi
        t = a0 + span * np.linspace(0, 1, max(100, int(span * r / step) + 1))
        return np.stack([c.x + r * np.cos(t), c.y + r * np.sin(t)], 1)
    v = np.array([(q.x, q.y) for q in dxfpath.make_path(e).flattening(0.001, segments=16)])
    pts = []
    for p0, p1 in zip(v[:-1], v[1:]):
        k = max(2, int(np.linalg.norm(p1 - p0) / step) + 1)
        pts += list(p0 + (p1 - p0) * np.linspace(0, 1, k)[:, None])
    return np.array(pts)


@pytest.mark.parametrize("name", NAMES)
def test_dxf_matches_primitives(name, tmp_path):
    pieces, stats, (_, _, vb, _) = fitted(name)
    f = tmp_path / f"{name}.dxf"
    primitives_to_dxf(pieces, vb[3], f)
    entities = list(ezdxf.readfile(f).modelspace())
    kinds = [e.dxftype() for e in entities]
    assert kinds.count("LINE") == stats["lines"]
    assert kinds.count("ARC") == stats["arcs"]
    assert kinds.count("CIRCLE") == stats["circles"]
    assert kinds.count("SPLINE") == stats["cubics"]
    # every entity is its primitive: two-sided distance between dense samples < 0.05 units
    exact = exact_samples(pieces, vb[3])
    assert len(exact) == len(entities)
    for e, q in zip(entities, exact):
        p = entity_points(e)
        d = max(cKDTree(q).query(p)[0].max(), cKDTree(p).query(q)[0].max())
        assert d < 0.05, (e.dxftype(), d)


def test_bezier_as_polyline(tmp_path):
    pieces, stats, (_, _, vb, _) = fitted(NAMES[0])
    doc = primitives_to_dxf(pieces, vb[3], bezier="polyline")
    kinds = [e.dxftype() for e in doc.modelspace()]
    assert "SPLINE" not in kinds and kinds.count("LWPOLYLINE") == stats["cubics"]


def test_arc_direction():
    """Quarter arc from (10, 0) to (0, 10) around the origin in SVG coordinates (y down): after the y flip it
    runs from (10, 0) to (0, -10), i.e. DXF start 270 deg, end 360 deg (counter-clockwise)."""
    m = {"type": "A", "c": np.array([0.0, 0.0]), "r": 10.0, "a0": 0.0, "span": np.pi / 2}
    doc = primitives_to_dxf([[(m, np.array([[10.0, 0.0], [0.0, 10.0]]))]], height=0.0)
    arc = next(iter(doc.modelspace()))
    assert (round(arc.dxf.start_angle) % 360, round(arc.dxf.end_angle) % 360) == (270, 0)
