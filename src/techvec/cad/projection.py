"""STEP models -> 2D projected edges (OpenCascade hidden-line removal)."""
from __future__ import annotations

import math

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepLib import BRepLib
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.GeomAbs import GeomAbs_BezierCurve, GeomAbs_BSplineCurve, GeomAbs_Circle, GeomAbs_Ellipse, GeomAbs_Line
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

_to_edge = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge  # OCP 7.x: Edge_s, 8.x: Edge
TOL = 1e-6
# view direction (where the part is seen from) and the "right" vector of the drawing
VIEWS = {
    "front": ((0, -1, 0), (1, 0, 0)),
    "top":   ((0, 0, 1), (1, 0, 0)),
    "right": ((1, 0, 0), (0, 1, 0)),
    "iso":   ((1, -1, 1), (1, 1, 0)),
}


def silence_occt():
    """Mute OpenCascade's console messages (thousands per model from bad STEP files)."""
    try:
        from OCP.Message import Message
        msgr = Message.DefaultMessenger_s()
        printers = msgr.Printers()
        for i in range(printers.Length(), 0, -1):
            msgr.RemovePrinter(printers.Value(i))
    except Exception:
        pass


def read_step(path: str):
    r = STEPControl_Reader()
    if r.ReadFile(path) != IFSelect_RetDone:
        return None
    r.TransferRoots()
    s = r.OneShape()
    return None if s.IsNull() else s


def count(shape, kind) -> int:
    n, e = 0, TopExp_Explorer(shape, kind)
    while e.More():
        n += 1
        e.Next()
    return n


def count_faces(shape) -> int:
    return count(shape, TopAbs_FACE)


def bbox(shape):
    b = Bnd_Box()
    BRepBndLib.Add_s(shape, b)
    lo, hi = b.CornerMin(), b.CornerMax()  # Get() is wrapped differently across OCP versions
    return lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z()


def hlr(shape, view_dir, x_dir, center):
    ax = gp_Ax2(gp_Pnt(*center), gp_Dir(*view_dir), gp_Dir(*x_dir))
    algo = HLRBRep_Algo()
    algo.Add(shape)
    algo.Projector(HLRAlgo_Projector(ax))
    algo.Update()
    algo.Hide()
    h = HLRBRep_HLRToShape(algo)
    out = {}
    # V*: visible, H*: hidden; *Compound: sharp edges, OutLine*: silhouettes (cylinders etc.)
    for key, fn in (("visible", h.VCompound), ("visible_outline", h.OutLineVCompound),
                    ("hidden", h.HCompound), ("hidden_outline", h.OutLineHCompound)):
        c = fn()
        if c is not None and not c.IsNull():
            BRepLib.BuildCurves3d_s(c, 1e-5)
            out[key] = c
    return out


def _xy(p):
    return [p.X(), p.Y()]


def discretize(ad: BRepAdaptor_Curve, deflection: float):
    u0, u1 = ad.FirstParameter(), ad.LastParameter()
    try:
        q = GCPnts_QuasiUniformDeflection(ad, deflection, u0, u1)
        if q.IsDone() and q.NbPoints() >= 2:
            return [_xy(q.Value(i)) for i in range(1, q.NbPoints() + 1)]
    except Exception:
        pass
    return [_xy(ad.Value(u0 + (u1 - u0) * t)) for t in np.linspace(0, 1, 32)]


def edges_to_primitives(compound, visible: bool, deflection: float, edge_kind: str = "sharp"):
    prims = []
    exp = TopExp_Explorer(compound, TopAbs_EDGE)
    while exp.More():
        edge = _to_edge(exp.Current())
        exp.Next()
        try:
            ad = BRepAdaptor_Curve(edge)
        except Exception:
            continue
        t = ad.GetType()
        u0, u1 = ad.FirstParameter(), ad.LastParameter()
        p0, pm, p1 = ad.Value(u0), ad.Value(0.5 * (u0 + u1)), ad.Value(u1)
        if p0.Distance(p1) < TOL and abs(u1 - u0) < TOL:
            continue
        full = abs(abs(u1 - u0) - 2 * math.pi) < 1e-4
        prim = {"visible": visible, "edge": edge_kind,
                "line_type": "continuous" if visible else "dashed"}
        if t == GeomAbs_Line:
            prim.update(type="line", p0=_xy(p0), p1=_xy(p1), pts=[_xy(p0), _xy(p1)])
        elif t == GeomAbs_Circle:
            c = ad.Circle()
            prim.update(type="circle" if full else "arc", center=_xy(c.Location()),
                        r=c.Radius(), p0=_xy(p0), pm=_xy(pm), p1=_xy(p1),
                        pts=discretize(ad, deflection))
        elif t == GeomAbs_Ellipse:
            e = ad.Ellipse()
            xd = e.XAxis().Direction()
            prim.update(type="ellipse", center=_xy(e.Location()), rx=e.MajorRadius(),
                        ry=e.MinorRadius(), angle=math.atan2(xd.Y(), xd.X()),
                        full=full,
                        p0=_xy(p0), p1=_xy(p1), pts=discretize(ad, deflection))
        elif t in (GeomAbs_BSplineCurve, GeomAbs_BezierCurve):
            prim.update(type="bspline", pts=discretize(ad, deflection))
        else:
            prim.update(type="other", pts=discretize(ad, deflection))
        if len(prim["pts"]) >= 2:
            prims.append(prim)
    return prims


EDGE_SETS = (("visible", True, "sharp"), ("visible_outline", True, "silhouette"),
             ("hidden", False, "sharp"), ("hidden_outline", False, "silhouette"))


def view_edges(shape, view: str, center, deflection: float) -> list[dict]:
    """Every edge of one view (VIEWS key) as primitives in model units: visible and hidden, sharp and silhouette."""
    view_dir, x_dir = VIEWS[view]
    comp = hlr(shape, view_dir, x_dir, center)
    prims = []
    for key, visible, kind in EDGE_SETS:
        if key in comp:
            prims += edges_to_primitives(comp[key], visible, deflection, kind)
    return prims
