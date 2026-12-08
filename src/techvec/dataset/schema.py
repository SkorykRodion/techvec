"""
Records of views/*.json and labels/*.json. Plain dicts in JSON; the TypedDicts below only document the keys.

Coordinates are [x, y]. In a ViewRecord they are model units in the view plane (y up); in Labels they are px of the
drawing canvas (y down, origin top left).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, TypedDict


class Primitive(TypedDict, total=False):
    type: Literal["line", "arc", "circle", "ellipse", "bspline", "other"]
    pts: list[list[float]]       # the curve sampled as a polyline (what is drawn and what the svg target holds)
    visible: bool                # False: hidden edge (drawn dashed when the view shows hidden lines)
    edge: str                    # sharp / silhouette (cad), center (centre line), or the annotation role
    line_type: Literal["continuous", "dashed", "dashdot"]
    p0: list[float]              # exact geometry: end points, middle point of an arc, circle / ellipse parameters
    pm: list[float]
    p1: list[float]
    center: list[float]
    r: float
    rx: float
    ry: float
    angle: float                 # ellipse major axis direction, radians
    full: bool                   # ellipse: closed
    # set by `techvec compose`
    in_gt: bool                  # drawn and in the vector target
    dup: bool                    # coincides with another edge in this view: neither drawn nor in the target
    role: str                    # annotation line: dimension / extension / leader / hatch / frame


class ViewRecord(TypedDict):
    """views/<name>.json: every edge of one view, before any choice about the drawing."""
    id: str                      # model id (ABC folder name)
    view: str                    # front / top / right / iso
    source: str                  # STEP file name
    primitives: list[Primitive]  # visible and hidden, sharp and silhouette edges


class Annotations(TypedDict):
    texts: list[dict]            # render.text.TextItem.to_dict(): text, font, cap, center, angle, kind, width, corners
    arrows: list[list[list[float]]]   # filled arrowhead polygons, px
    counts: dict


class Labels(TypedDict, total=False):
    """labels/<name>.json: the drawing as vectors, input of `techvec raster`."""
    id: str
    view: str
    source: str
    width: int                   # canvas, px
    height: int
    hidden_in_gt: bool           # hidden edges are drawn (dashed) and in the target
    primitives: list[Primitive]  # all edges of the view and the annotation lines; in_gt marks what is drawn
    annotations: Annotations     # text and arrowheads: drawn, not in the vector target


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def write_json(path: Path, record: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
