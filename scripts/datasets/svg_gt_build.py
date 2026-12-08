"""SVG drawings from Wikimedia Commons (data/svg_gt, sources.csv) -> a test set with ground truth.

    uv run python scripts/datasets/svg_gt_build.py         # data/svg_gt_clean, data/svg_gt_scan (CPU, Inkscape)

  <out>/png/1/<name>.png     raster, long side 1024, every line black on white, text and arrowheads kept
  <out>/svg/<name>.svg       ground truth: axes of the strokes (M/L), px of the raster
  <out>/labels/<name>.json   primitives (line / arc / curve) after the cuts below, for seg_ratio and --detail
  <out>/mask/<name>.png      1 = text, 2 = other ink that is not in the ground truth (arrowheads, fills, patterns)
  <out>/overlay/<name>.png   ground truth over the raster, to look at
  clean: as drawn.  scan: tilted by up to TILT degrees (the ground truth with it), then the scan degradation of
  raster_v2 (dataset v3: blur, contrast, noise, ink level); seeded per drawing name.

In the ground truth: stroked shapes with all transforms and inherited style, dashed lines as solid axes. Not in it:
text, markers (arrowheads), shapes filled dark, patterns, strokes without colour or white. A stroke counts only where
it is visible: inside its clipPath, inside the page, and with ink in a rendering without text, markers and dashes
(covers what later white fills hide). Remnants shorter than MIN_RUN px are dropped.
Then: dashed axes drawn as separate strokes (in the drawings of BRIDGE: three or more collinear thin pieces of one
width) become one line, like dasharray ones (bridge); a curve drawn as many short segments becomes one primitive
(smooth); letters drawn as strokes (TEXT_STROKES) go to the text mask.
"""
import argparse
import copy
import json
import math
import random
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MPath
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage
from svgpathtools import Arc, Line, parse_path
from svgpathtools.parser import parse_transform

SIDE, MARGIN, TILT, MIN_RUN, JOIN = 1024, 0.02, 1.5, 4.0, 1.5
NS = "{http://www.w3.org/2000/svg}"
UNITS = {"": 1.0, "px": 1.0, "pt": 96 / 72, "pc": 16.0, "mm": 96 / 25.4, "cm": 96 / 2.54, "in": 96.0}
NAMED = {"black": "#000000", "white": "#ffffff", "gray": "#808080", "grey": "#808080", "blue": "#0000ff",
         "red": "#ff0000", "green": "#008000", "yellow": "#ffff00"}
TEXT_STROKES = {"acotacion": 24.0}      # letters are strokes: clusters of subpaths with at most this extent, px
GAP_MAX = 40.0                          # longest gap of a dashed axis drawn as separate strokes, px
BRIDGE = {"acotacion", "collecteur", "cone_oblique", "coude_cylindrique", "cylindre_oblique", "klad_przesuniety",
          "montage_roulements", "tremie", "tronc_cone"}      # drawings with such axes (found by eye)
INHERIT = ("stroke", "fill", "stroke-width", "stroke-opacity", "fill-opacity", "visibility")
SKIP = {"defs", "marker", "pattern", "clipPath", "mask", "symbol", "metadata", "title", "desc", "foreignObject",
        "linearGradient", "radialGradient", "filter", "namedview", "script", "style"}
TEXT = {"text", "tspan", "flowRoot"}


def tag(e):
    return e.tag.split("}")[-1] if isinstance(e.tag, str) else ""


def num(v, d=0.0):
    m = re.match(r"\s*([-+]?[0-9.]+(?:[eE][-+]?\d+)?)\s*([a-z]*)", v or "")
    return float(m[1]) * UNITS.get(m[2], 1.0) if m else d


def style(e):
    s = {k: e.get(k) for k in (*INHERIT, "display", "opacity", "clip-path", "stroke-dasharray") if e.get(k) is not None}
    for part in (e.get("style") or "").split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            s[k.strip()] = v.strip()
    return s


def lum(c):
    """Luminance 0..1 of a CSS colour; None for none / transparent / url(...)."""
    c = (c or "none").strip().lower()
    c = NAMED.get(c, c)
    if c in ("none", "transparent") or c.startswith("url"):
        return None
    if re.fullmatch(r"#[0-9a-f]{3}", c):
        c = "#" + "".join(2 * x for x in c[1:])
    if re.match(r"#[0-9a-f]{6}", c):
        rgb = [int(c[i:i + 2], 16) for i in (1, 3, 5)]
    else:
        m = re.findall(r"[0-9.]+", c)
        if not c.startswith("rgb") or len(m) < 3:
            return 0.0
        rgb = [float(x) for x in m[:3]]
    return (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255


def blackened(c, what):
    """Stroke: black unless white. Fill: white stays, the rest black (the drawing is black on white)."""
    v = lum(c)
    if v is None:
        return c
    return "#ffffff" if v > (0.9 if what == "stroke" else 0.8) else "#000000"


def set_style(e, **kw):
    s = {**{k.strip(): v.strip() for k, v in (p.split(":", 1) for p in (e.get("style") or "").split(";") if ":" in p)},
         **{k.replace("_", "-"): v for k, v in kw.items()}}
    e.set("style", ";".join(f"{k}:{v}" for k, v in s.items()))


def restyle(e, mode):
    """mode: full / notext / gt (no text, markers, dashes, dark fills without stroke, patterns)."""
    for c in list(e):
        t = tag(c)
        if (mode != "full" and t in TEXT) or t in ("foreignObject", "script"):
            e.remove(c)
            continue
        restyle(c, mode)
    if not isinstance(e.tag, str):
        return
    s = style(e)
    kw = {}
    for k in ("stroke", "fill"):
        if k in s:
            kw[k] = blackened(s[k], k)
            if mode == "gt" and s[k].startswith("url"):
                kw[k] = "none"
    if num(s.get("stroke-opacity", "1"), 1.0) > 0.05:          # half-transparent strokes are drawn black too
        if "stroke-opacity" in s:
            kw["stroke-opacity"] = "1"
    if mode == "gt":
        for k in ("marker", "marker-start", "marker-mid", "marker-end"):
            if k in s or e.get(k):
                kw[k] = "none"
                e.attrib.pop(k, None)
        for p in (e.get("style") or "").split(";"):
            if p.strip().startswith("marker"):
                kw[p.split(":")[0].strip()] = "none"
        if "stroke-dasharray" in s:
            kw["stroke-dasharray"] = "none"
            e.attrib.pop("stroke-dasharray", None)
    if kw:
        set_style(e, **kw)


def page(root):
    vb = root.get("viewBox")
    if vb:
        return [float(v) for v in re.split(r"[ ,]+", vb.strip())]
    return [0.0, 0.0, num(root.get("width")), num(root.get("height"))]


def frame(root, tilt):
    """(matrix page -> px, W, H) with a margin; tilt in degrees about the centre."""
    x0, y0, w, h = page(root)
    k = SIDE / (max(w, h) * (1 + 2 * MARGIN))
    W, H = (int(round(v * (1 + 2 * MARGIN) * k)) for v in (w, h))
    M = np.array([[k, 0, W / 2 - k * (x0 + w / 2)], [0, k, H / 2 - k * (y0 + h / 2)], [0, 0, 1.0]])
    a = math.radians(tilt)
    c, s = math.cos(a), math.sin(a)
    T = np.array([[1, 0, W / 2], [0, 1, H / 2], [0, 0, 1.0]])
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return T @ R @ np.linalg.inv(T) @ M, W, H


def rendered(root, mode, M, W, H, scale=1):
    """Gray array (0 = black) of the restyled drawing at W x H (times scale)."""
    r = copy.deepcopy(root)
    if mode != "full":
        drop_dark_fills(r, mode)
    restyle(r, mode)
    g = ET.Element(NS + "g", {"transform": "matrix(%s)" % ",".join(f"{v:.9g}" for v in (
        M[0, 0], M[1, 0], M[0, 1], M[1, 1], M[0, 2], M[1, 2]))})
    for c in list(r):
        r.remove(c)
        g.append(c)
    r.append(g)
    r.set("width", str(W)), r.set("height", str(H)), r.set("viewBox", f"0 0 {W} {H}")
    r.attrib.pop("preserveAspectRatio", None)
    with tempfile.TemporaryDirectory() as d:
        f, o = Path(d) / "a.svg", Path(d) / "a.png"
        ET.ElementTree(r).write(f, encoding="utf-8", xml_declaration=True)
        subprocess.run(["inkscape", "--export-type=png", "--export-area-page", f"--export-width={W * scale}",
                        f"--export-height={H * scale}", "-b", "white", "-y", "1", "-o", str(o), str(f)],
                       check=True, capture_output=True)
        return np.asarray(Image.open(o).convert("L"), np.uint8)


def drop_dark_fills(root, mode):
    """mode gt: filled dark shapes disappear (solid objects, arrowheads, text drawn as paths)."""
    if mode != "gt":
        return
    for e, st, _, _ in walk(root, np.eye(3)):
        if dark_fill(e, st):
            set_style(e, fill="none", stroke="none")


def shape_path(e):
    t, g = tag(e), lambda k: num(e.get(k))
    if t == "path":
        return parse_path(e.get("d") or "")
    if t == "line":
        d = f"M {g('x1')} {g('y1')} L {g('x2')} {g('y2')}"
    elif t in ("polyline", "polygon"):
        p = re.findall(r"[-+]?[0-9.]+(?:[eE][-+]?\d+)?", e.get("points") or "")
        if len(p) < 4:
            return parse_path("")
        d = "M " + " L ".join(f"{p[i]} {p[i + 1]}" for i in range(0, len(p) - 1, 2)) + (" Z" if t == "polygon" else "")
    elif t == "rect":
        x, y, w, h = g("x"), g("y"), g("width"), g("height")
        rx, ry = e.get("rx"), e.get("ry")
        rx, ry = num(rx if rx is not None else ry), num(ry if ry is not None else rx)
        rx, ry = min(rx, w / 2), min(ry, h / 2)
        if rx > 0 and ry > 0:
            a = f"A {rx} {ry} 0 0 1"
            d = (f"M {x + rx} {y} L {x + w - rx} {y} {a} {x + w} {y + ry} L {x + w} {y + h - ry} {a} {x + w - rx} {y + h} "
                 f"L {x + rx} {y + h} {a} {x} {y + h - ry} L {x} {y + ry} {a} {x + rx} {y}")
        else:
            d = f"M {x} {y} L {x + w} {y} L {x + w} {y + h} L {x} {y + h} Z"
    elif t in ("circle", "ellipse"):
        cx, cy = g("cx"), g("cy")
        rx, ry = (g("r"), g("r")) if t == "circle" else (g("rx"), g("ry"))
        d = f"M {cx + rx} {cy} A {rx} {ry} 0 1 1 {cx - rx} {cy} A {rx} {ry} 0 1 1 {cx + rx} {cy}"
    else:
        return None
    return parse_path(d)


def walk(e, M, st=None, clips=()):
    """Shapes in paint order: (element, effective style, matrix, ((clip element, matrix), ...))."""
    st = dict(st or {"stroke": "none", "fill": "black", "stroke-width": "1"})
    t = tag(e)
    if t in SKIP or t in TEXT or t == "":
        return
    own = style(e)
    if own.get("display") == "none":
        return
    if e.get("transform"):
        M = M @ parse_transform(e.get("transform"))
    st.update({k: v for k, v in own.items() if k in INHERIT and v != "inherit"})
    if own.get("clip-path", "none").startswith("url"):
        clips = (*clips, (re.search(r"#([^)\"']+)", own["clip-path"])[1], M))
    if t in ("path", "line", "polyline", "polygon", "rect", "circle", "ellipse"):
        yield e, st, M, clips
    for c in e:
        yield from walk(c, M, st, clips)


def area(path):
    P = np.array([s.point(u) for s in path for u in np.linspace(0, 1, 8)])
    if len(P) < 3:
        return 0.0
    x, y = P.real, P.imag
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def visible_paint(st, what):
    v = lum(st.get(what))
    return v is not None and v <= 0.9 and num(st.get(f"{what}-opacity", "1"), 1.0) > 0.05 and \
        st.get("visibility", "visible") == "visible"


def dark_fill(e, st):
    """A solid dark object (a line or an open curve left with the default black fill of SVG has hardly any area)."""
    if not visible_paint(st, "fill") or lum(st["fill"]) > 0.8:
        return False
    p = shape_path(e)
    return p is not None and len(p) > 0 and area(p) > 1e-3


def apply(M, z):
    z = np.asarray(z)
    return np.stack([M[0, 0] * z.real + M[0, 1] * z.imag + M[0, 2], M[1, 0] * z.real + M[1, 1] * z.imag + M[1, 2]], -1)


def seg_px(seg, M, step=0.5):
    n = 2 if isinstance(seg, Line) else 64
    P = apply(M, [seg.point(u) for u in np.linspace(0, 1, n)])
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    n = max(2, int(math.ceil(L / step)) + 1)
    return apply(M, [seg.point(u) for u in np.linspace(0, 1, n)]), L


def runs_of(ok, P):
    """Visible runs [(i0, i1)], gaps up to JOIN px bridged, runs shorter than MIN_RUN px dropped (not whole pieces)."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    if ok.all():
        return [(0, len(P) - 1)]
    out = []
    i = 0
    while i < len(ok):
        if ok[i]:
            j = i
            while j + 1 < len(ok) and ok[j + 1]:
                j += 1
            if out and s[i] - s[out[-1][1]] <= JOIN:
                out[-1] = (out[-1][0], j)
            else:
                out.append((i, j))
            i = j + 1
        else:
            i += 1
    return [(a, b) for a, b in out if s[b] - s[a] >= MIN_RUN]


def same_circle(a, b):
    return isinstance(a, Arc) and isinstance(b, Arc) and abs(a.center - b.center) < 1e-3 * abs(a.radius) and \
        abs(a.radius - b.radius) < 1e-3 * abs(a.radius)


def ground_truth(root, M, ink, name=""):
    """[{type, pts}] in px; ink: darkness 0..1 of the gt rendering at 2x."""
    defs = {e.get("id"): e for e in root.iter() if e.get("id")}
    near = ndimage.maximum_filter(ink, 5)                  # +- 1 px of the raster
    H, W = ink.shape[0] / 2, ink.shape[1] / 2
    prims, text = [], []
    drop = set()
    if name in TEXT_STROKES:
        subs, ids = [], []
        for n, (e, st, Me, _) in enumerate(walk(root, M)):
            if visible_paint(st, "stroke") and not dark_fill(e, st):
                for k, sp in enumerate((shape_path(e) or parse_path("")).continuous_subpaths()):
                    subs.append((np.concatenate([seg_px(g, Me, 1.0)[0] for g in sp]), len(sp)))
                    ids.append((n, k))
        L = letters(subs, TEXT_STROKES[name])
        drop, text = {ids[i] for i in L}, [subs[i][0] for i in L]
    for n, (e, st, Me, clips) in enumerate(walk(root, M)):
        if not visible_paint(st, "stroke") or num(st.get("stroke-width"), 1.0) <= 0 or dark_fill(e, st):
            continue
        path = shape_path(e)
        if not path:
            continue
        w = num(st.get("stroke-width"), 1.0) * math.sqrt(abs(np.linalg.det(Me[:2, :2])))
        masks = []
        for cid, Mc in clips:
            c = defs.get(cid)
            for q, _, Mq, _ in ([] if c is None else [x for k in c for x in walk(k, Mc)]):
                cp = shape_path(q)
                if cp:
                    masks.append(MPath(np.concatenate([seg_px(s, Mq, 1.0)[0] for s in cp])))
        last = None
        segs = [g for k, sp in enumerate(path.continuous_subpaths()) if (n, k) not in drop for g in sp] if drop else path
        for seg in segs:
            P, L = seg_px(seg, Me)
            if L < 0.2:
                continue
            ok = (P[:, 0] >= 0) & (P[:, 1] >= 0) & (P[:, 0] < W) & (P[:, 1] < H)
            for m in masks:
                ok &= m.contains_points(P, radius=0.5) | m.contains_points(P, radius=-0.5)
            ij = np.clip((P * 2).astype(int), 0, [ink.shape[1] - 1, ink.shape[0] - 1])
            ok &= near[ij[:, 1], ij[:, 0]] > 0.15
            kind = "line" if isinstance(seg, Line) else "arc" if isinstance(seg, Arc) else "curve"
            for i, j in runs_of(ok, P):
                Q = P[[i, j]] if kind == "line" else P[i:j + 1]
                prev = prims[-1] if prims and last is not None else None
                if prev is not None and np.linalg.norm(prev["pts"][-1] - Q[0]) < 0.3 and (
                        (kind == prev["type"] == "line" and collinear(prev["pts"], Q)) or same_circle(last, seg)):
                    prev["pts"] = np.array([prev["pts"][0], Q[-1]]) if kind == "line" else np.concatenate([prev["pts"], Q[1:]])
                else:
                    prims.append({"type": kind, "pts": Q, "w": w})
                last = seg
            if not len(runs_of(ok, P)):
                last = None
    prims = smooth(prims)
    prims, n = bridge(prims) if name in BRIDGE else (prims, 0)
    return prims, text, n


def bridge(prims):
    """Chains of >= 3 collinear pieces of one width (thin: under 0.6 of the widest line) whose gaps (at most GAP_MAX px)
    are not longer than the longest piece; at least two gaps of 2 px or more."""
    thin = 0.6 * max(p["w"] for p in prims)
    L = []
    for i, p in enumerate(prims):
        if p["type"] == "curve" and len(p["pts"]) > 1:       # a straight Bezier is a line
            u = p["pts"][-1] - p["pts"][0]
            q = p["pts"] - p["pts"][0]
            if np.linalg.norm(u) > 0.5 and np.abs(q[:, 0] * u[1] - q[:, 1] * u[0]).max() < 0.3 * np.linalg.norm(u):
                prims[i] = p = {**p, "type": "line", "pts": p["pts"][[0, -1]]}
        if p["type"] == "line" and p["w"] <= thin:
            L.append(i)
    used, out, n = set(), [], 0
    for i in L:
        if i in used:
            continue
        P = prims[i]["pts"]
        if np.linalg.norm(P[-1] - P[0]) < 1.0:
            continue
        u = (P[-1] - P[0]) / np.linalg.norm(P[-1] - P[0])
        nrm = np.array([-u[1], u[0]])
        fam = []
        for j in L:
            Q = prims[j]["pts"]
            if j in used or abs(prims[j]["w"] - prims[i]["w"]) > 0.05 or np.abs((Q - P[0]) @ nrm).max() > 0.7:
                continue
            t = np.sort((Q - P[0]) @ u)
            fam.append((t[0], t[1], j))
        fam.sort()
        k = [f[2] for f in fam].index(i)
        chain = [fam[k]]
        lmax = fam[k][1] - fam[k][0]
        a, b = k - 1, k + 1                              # grow both ways over gaps
        while True:
            grown = False
            if b < len(fam) and fam[b][0] - max(c[1] for c in chain) <= min(GAP_MAX, max(lmax, fam[b][1] - fam[b][0])):
                chain.append(fam[b]); lmax = max(lmax, fam[b][1] - fam[b][0]); b += 1; grown = True
            if a >= 0 and min(c[0] for c in chain) - fam[a][1] <= min(GAP_MAX, max(lmax, fam[a][1] - fam[a][0])):
                chain.insert(0, fam[a]); lmax = max(lmax, fam[a][1] - fam[a][0]); a -= 1; grown = True
            if not grown:
                break
        ends = np.maximum.accumulate([c[1] for c in chain])
        gaps = [c2[0] - e for e, c2 in zip(ends, chain[1:])]
        if len(chain) < 3 or sum(g >= 2.0 for g in gaps) < 2:
            continue
        used |= {c[2] for c in chain}
        t0, t1 = chain[0][0], max(c[1] for c in chain)
        out.append({"type": "line", "pts": np.array([P[0] + t0 * u, P[0] + t1 * u]), "w": prims[i]["w"], "bridged": True})
        n += 1
    return [p for i, p in enumerate(prims) if i not in used] + out, n


def smooth(prims, max_len=25.0):
    """Consecutive short line pieces that turn by little -> one curve."""
    out = []
    for p in prims:
        q = out[-1] if out else None
        if q is not None and p["type"] == "line" and q["type"] in ("line", "poly") and not p.get("bridged") and \
                np.linalg.norm(q["pts"][-1] - p["pts"][0]) < 0.3:
            u, v = q["pts"][-1] - q["pts"][-2], p["pts"][-1] - p["pts"][0]
            lu, lv = np.linalg.norm(u), np.linalg.norm(v)
            if max(lu, lv) < max_len and math.degrees(math.acos(np.clip(u @ v / (lu * lv), -1, 1))) < 25:
                out[-1] = {**q, "type": "poly", "pts": np.concatenate([q["pts"], p["pts"][1:]])}
                continue
        out.append(p)
    return [{**p, "type": "curve"} if p["type"] == "poly" else p for p in out]


def letters(subs, size):
    """Indices of subpaths that are letters: clusters (8 px apart) of subpaths no larger than `size` px, with at least
    one of several segments (a dash of an axis is a single one)."""
    small = [i for i, (P, _) in enumerate(subs) if (P.max(0) - P.min(0)).max() <= size]
    out, left = [], set(small)
    while left:
        c, todo = [], [left.pop()]
        while todo:
            i = todo.pop()
            c.append(i)
            near = [j for j in left if np.linalg.norm(subs[i][0][:, None] - subs[j][0][None], axis=2).min() <= 8.0]
            left -= set(near)
            todo += near
        if any(subs[i][1] > 1 for i in c):
            out += c
    return set(out)


def collinear(A, B):
    u, v = A[-1] - A[0], B[-1] - B[0]
    return abs(u[0] * v[1] - u[1] * v[0]) <= 0.01 * np.linalg.norm(u) * np.linalg.norm(v) and u @ v > 0


def scanned(gray, rng):
    """The scan branch of render.raster.rasterize (dataset v3) on a rendered drawing."""
    alpha = Image.fromarray(255 - gray).filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.1)))
    a = np.asarray(alpha, np.float32) * rng.uniform(0.7, 1.0)
    a = a + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 10), a.shape)
    a = np.clip(a, 0, 255) / 255
    ink = rng.randint(0, 60)
    return np.clip(255 * (1 - a) + ink * a, 0, 255).astype(np.uint8)


def build(svg, out, kind):
    name = svg.stem
    rng = random.Random(f"{kind}:{name}")
    root = ET.parse(svg).getroot()
    M, W, H = frame(root, rng.uniform(-TILT, TILT) if kind == "scan" else 0.0)
    full = rendered(root, "full", M, W, H)
    notext = rendered(root, "notext", M, W, H)
    gt_ink = 1 - rendered(root, "gt", M, W, H, 2) / 255.0
    prims, text, bridged = ground_truth(root, M, gt_ink, name)
    widths = [p["w"] for p in prims]
    cov = np.zeros((H, W), bool)
    for p in prims:
        ij = np.clip(np.round(np.stack(_dense(p["pts"]), 1)).astype(int), 0, [W - 1, H - 1])
        cov[ij[:, 1], ij[:, 0]] = True
    dist = ndimage.distance_transform_edt(~cov)
    r = max(2.5, 0.5 * max(widths) + 1.5)
    mask = np.zeros((H, W), np.uint8)
    mask[(full < 128) & (dist > r)] = 2
    mask[(full.astype(int) - notext) < -40] = 1
    if text:
        tm = Image.new("L", (W, H), 0)
        for P in text:
            ImageDraw.Draw(tm).line([tuple(q) for q in P], fill=1, width=3)
        mask[(np.asarray(tm) > 0) & (full < 200)] = 1
    for d in ("png/1", "svg", "labels", "mask", "overlay"):
        (out / d).mkdir(parents=True, exist_ok=True)
    Image.fromarray(scanned(full, rng) if kind == "scan" else full).convert("RGB").save(out / f"png/1/{name}.png")
    Image.fromarray(mask).save(out / f"mask/{name}.png")
    body = "\n".join('<path d="M ' + " L ".join(f"{x:.3f} {y:.3f}" for x, y in p["pts"]) + '"/>' for p in prims)
    (out / f"svg/{name}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
        f'<g fill="none" stroke="black" stroke-width="1">\n{body}\n</g>\n</svg>\n')
    (out / f"labels/{name}.json").write_text(json.dumps({"name": name, "width": W, "height": H, "primitives": [
        {"type": p["type"], "in_gt": True, "visible": True, "pts": np.round(p["pts"], 3).tolist()} for p in prims]}))
    z = 2
    ov = Image.blend(Image.fromarray(full).convert("RGB"), Image.new("RGB", (W, H), "white"), 0.55).resize((W * z, H * z))
    a = np.asarray(ov).copy()
    m = np.asarray(Image.fromarray(mask).resize((W * z, H * z), Image.NEAREST))
    a[m == 1], a[m == 2] = (120, 160, 255), (255, 190, 60)
    ov = Image.fromarray(a)
    d = ImageDraw.Draw(ov)
    for p in prims:
        d.line([tuple(q * z) for q in p["pts"]], width=2 if p.get("bridged") else 1,
               fill=(0, 170, 170) if p.get("bridged") else {"line": (220, 0, 0), "arc": (0, 140, 0)}.get(p["type"], (170, 0, 200)))
    ov.save(out / f"overlay/{name}.png")
    c = {k: sum(p["type"] == k for p in prims) for k in ("line", "arc", "curve")}
    print(f"{kind} {name}: {W}x{H}, primitives {len(prims)} {c}, bridged axes {bridged}, stroke width px median {np.median(widths):.2f} "
          f"min {min(widths):.2f} max {max(widths):.2f}, text px {(mask == 1).sum()}, other px {(mask == 2).sum()}", flush=True)


def _dense(P):
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    u = np.arange(0, d[-1] + 0.25, 0.5)
    return np.interp(u, d, P[:, 0]), np.interp(u, d, P[:, 1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="data/svg_gt", help="the downloaded SVG files")
    ap.add_argument("--out", default="data/svg_gt_", help="prefix of the output folders (+ clean / scan)")
    ap.add_argument("--kinds", default="clean,scan")
    ap.add_argument("--only", default="", help="drawing names, comma-separated (default: all)")
    a = ap.parse_args()
    for kind in a.kinds.split(","):
        for f in sorted(Path(a.src).glob("*.svg")):
            if not a.only or f.stem in a.only.split(","):
                build(f, Path(a.out + kind), kind)
