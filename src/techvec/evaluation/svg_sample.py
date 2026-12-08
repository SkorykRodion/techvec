"""
What both metric groups (evaluation.metrics, evaluation.topology) read from a predicted SVG and a test set: the
paths, points sampled along them, the frame of the labels, the masks of ink that is not in the labels.

Predicted coordinates are brought to the canvas of the labels by width / height (or viewBox) of the two SVGs, so
the input scale of the method (resize_to, the 2x output grid of S1) does not change the result.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import numpy as np
from svgpathtools import Document, svg2paths

MASK_R = 3.0      # px of the labels around masked ink


def _num(v):
    if v is None:
        return None
    m = re.match(r"\s*([0-9.eE+-]+)", str(v))
    return float(m.group(1)) if m else None


def canvas_size(svg_file):
    """-> ((x0, y0, width, height) of the viewBox, (width, height) attributes)."""
    root = ET.parse(svg_file).getroot()
    w, h = _num(root.get("width")), _num(root.get("height"))
    vb = root.get("viewBox")
    if vb:
        x0, y0, vw, vh = [float(t) for t in re.split(r"[ ,]+", vb.strip())[:4]]
    else:
        x0, y0, vw, vh = 0.0, 0.0, w, h
    if w is None or h is None:
        w, h = vw, vh
    return (x0, y0, vw, vh), (w, h)


def load_paths(svg_file):
    """Non-empty paths; Document applies the transforms of groups, svg2paths is the fallback."""
    try:
        return [p for p in Document(str(svg_file)).paths() if len(p)]
    except Exception:  # noqa: BLE001, S110  any SVG Document cannot read
        pass
    paths, _ = svg2paths(str(svg_file))
    return [p for p in paths if len(p)]


def sample_points(paths, step):
    """Points every `step` along every segment (both ends included) -> (N, 2)."""
    pts = []
    for p in paths:
        for seg in p:
            try:
                L = seg.length(error=1e-3)
            except Exception:  # noqa: BLE001  degenerate segment
                L = abs(seg.end - seg.start)
            n = max(2, int(np.ceil(L / step)) + 1)
            t = np.linspace(0, 1, n)
            try:
                z = np.asarray(seg.points(t))
            except Exception:  # noqa: BLE001  segment types without vectorised points()
                z = np.array([seg.point(tt) for tt in t])
            pts.append(np.stack([z.real, z.imag], 1))
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def count_nodes(paths):
    """End and control points: how much a person would edit."""
    nodes = 0
    for p in paths:
        if not len(p):
            continue
        nodes += 1  # start of the path
        for seg in p:
            nodes += {"Line": 1, "QuadraticBezier": 2, "CubicBezier": 3, "Arc": 1}.get(type(seg).__name__, 1)
    return nodes


def to_gt_frame(pts, pred_svg, gt_svg):
    """viewBox of the prediction -> px of the labels (x and y scaled separately)."""
    (px0, py0, pvw, pvh), _ = canvas_size(pred_svg)
    (gx0, gy0, gvw, gvh), _ = canvas_size(gt_svg)
    sx, sy = gvw / pvw, gvh / pvh
    return np.stack([(pts[:, 0] - px0) * sx + gx0, (pts[:, 1] - py0) * sy + gy0], 1)


def mask_near(mask_file):
    """{"nt": near text, "ng": near text or other ink that is not in the labels} (H x W, bool) from a mask image
    in the frame of the labels: 1 = text, 2 = other (arrowheads, fills, patterns)."""
    from PIL import Image
    from scipy.ndimage import distance_transform_edt
    m = np.asarray(Image.open(mask_file))
    near = lambda b: distance_transform_edt(~b) <= MASK_R if b.any() else np.zeros(m.shape, bool)
    return {"nt": near(m == 1), "ng": near(m > 0)}


def off_mask(pts, near):
    ij = np.clip(np.round(pts).astype(int), 0, [near.shape[1] - 1, near.shape[0] - 1])
    return ~near[ij[:, 1], ij[:, 0]]
