"""
Fitted primitives (geometry.fit format) -> DXF.

  LINE    straight pieces
  ARC     circular arcs (counter-clockwise from start to end angle, as DXF requires)
  CIRCLE  closed strokes fitted by a full circle
  SPLINE  cubic Bezier pieces: degree 3, the 4 control points, clamped knots [0,0,0,0,1,1,1,1] - the same curve,
          not an approximation (bezier="polyline" writes an LWPOLYLINE through samples instead, for viewers
          without spline support)

Coordinates: SVG user units of the fitted drawing with the y axis flipped (DXF y points up), times `scale`
(e.g. mm per pixel when the scan resolution is known). Units are written as unitless unless `units` is given.

Line types (optional, geometry.linetype, same nesting as the pieces): patterned pieces get the standard DXF line
type (DASHED / DASHDOT / DIVIDE) and a line type scale = measured dash / dash of the pattern, so the dashes have the
drawn length; `px` = SVG units per image pixel (the measured lengths are in image pixels).
Masked text (optional): rectangles on layer TEXT.
"""
from __future__ import annotations

import math

import ezdxf
import numpy as np

LAYER = "VECTOR"
TEXT_LAYER = "TEXT"


def _flip(p, height, scale):
    return (float(p[0]) * scale, (height - float(p[1])) * scale)


def _arc_angles(m):
    """SVG arc (start angle a0, signed span, y down) -> DXF (start, end) in degrees, counter-clockwise, y up.
    Flipping y negates angles and the direction of travel."""
    a, s = -m["a0"], -m["span"]
    start, end = (a, a + s) if s >= 0 else (a + s, a)
    return math.degrees(start) % 360, math.degrees(end) % 360


def _attribs(lt, px, scale):
    from techvec.geometry.linetype import DXF_LINETYPES
    attr = {"layer": LAYER}
    if lt is not None and lt.kind in DXF_LINETYPES and lt.dash > 0:
        name, pattern_dash = DXF_LINETYPES[lt.kind]
        attr.update(linetype=name, ltscale=lt.dash * px * scale / pattern_dash)
    return attr


def primitives_to_dxf(all_pieces, height, path=None, scale=1.0, bezier="spline", units=None, polyline_step=1.0,
                      linetypes=None, px=1.0, text_boxes=None):
    """Write (or return, if path is None) a DXF document. height: canvas height in SVG units (for the y flip)."""
    doc = ezdxf.new("R2010", setup=linetypes is not None)
    if units is not None:
        doc.units = units
    doc.layers.add(LAYER)
    msp = doc.modelspace()
    for si, pieces in enumerate(all_pieces):
        lts = linetypes[si] if linetypes is not None else [None] * len(pieces)
        if len(pieces) == 1 and pieces[0][0] == "circle":
            m = pieces[0][1]
            msp.add_circle(_flip(m["c"], height, scale), m["r"] * scale, dxfattribs=_attribs(lts[0], px, scale))
            continue
        for (m, P), lt in zip(pieces, lts):
            attr = _attribs(lt, px, scale)
            if m["type"] == "L":
                msp.add_line(_flip(P[0], height, scale), _flip(P[-1], height, scale), dxfattribs=attr)
            elif m["type"] == "A":
                start, end = _arc_angles(m)
                msp.add_arc(_flip(m["c"], height, scale), m["r"] * scale, start, end, dxfattribs=attr)
            elif bezier == "polyline":
                from techvec.geometry.primitives import bez
                c = m["ctrl"]
                L = sum(np.linalg.norm(np.diff(c, axis=0), axis=1))
                t = np.linspace(0, 1, max(4, int(L / polyline_step) + 1))
                msp.add_lwpolyline([_flip(q, height, scale) for q in bez(c, t)], dxfattribs=attr)
            else:
                msp.add_open_spline([_flip(q, height, scale) for q in m["ctrl"]], degree=3, dxfattribs=attr)
    if text_boxes:                                    # masked text regions (SVG units), for a later OCR step
        doc.layers.add(TEXT_LAYER, color=3)
        for x0, y0, x1, y1 in text_boxes:
            msp.add_lwpolyline([_flip(p, height, scale) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))],
                               close=True, dxfattribs={"layer": TEXT_LAYER})
    if path is not None:
        doc.saveas(path)
    return doc
