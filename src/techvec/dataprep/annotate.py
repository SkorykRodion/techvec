"""
Annotations on a synthetic drawing (dataset v3): dimensions, text, hatching, title block.

    ann = annotate(prims, w, h, rng)       # prims: the view's primitives in px (with in_gt)
    ann.lines   new primitives (dimension / extension / leader / hatch / frame lines), drawn and in the target
    ann.arrows  filled arrowheads (polygons, px): ink, not lines; the dimension line ends at the tip
    ann.texts   text items: string, font, cap height, centre, baseline angle, kind (dimension / label / note / title)
    ann.w, ann.h  canvas size (a title block may extend it to the right / bottom)

What goes into the vector target: every line a draughtsman draws (dimension and extension lines, leaders, hatching,
frame) is a line the vectoriser should return, so it is in the target with its role (prim["role"]). Text and filled
arrowheads are not lines: they are drawn into the raster and into the annotation label map (render/raster.py), and the
network learns to leave them out of the distance field.

Placement avoids the part's own lines (an occupancy raster of everything drawn so far): dimension lines and text
stay clear of geometry, except for a share of text placed touching or crossing lines on purpose (the case the old
rule-based text masking could not handle).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from techvec.render.text import FONT_DIRS, TextItem, fonts, text_width

NOTES = ["1. Розміри для довідок.", "2. Невказані граничні відхилення H14, h14, ±IT14/2.", "Ra 3,2", "Ra 6,3",
         "Rz 20", "3 отв.", "2 фаски", "Сталь 45 ДСТУ 7809", "Покриття Ц9.хр", "*Розмір для довідок",
         "Масштаб 1:2", "Вид А", "Технічні вимоги", "HRC 40...45", "Гартувати", "Невказані радіуси 2 мм",
         "ALL DIMENSIONS IN MM", "UNLESS OTHERWISE SPECIFIED", "BREAK SHARP EDGES", "TOLERANCES ±0.1",
         "MATERIAL: AL 6061-T6", "FINISH: ANODIZE", "SCALE 1:1", "DO NOT SCALE DRAWING", "Allgemeintoleranz ISO 2768-m",
         "Werkstoff: S235JR", "Kanten gebrochen 0,5x45°", "4x M6", "2x Ø8 H7", "NOTES:", "DETAIL B", "SECTION A-A",
         "Розріз А-А", "Б (2:1)", "Креслення деталі", "Арк. 1", "Літ.", "Маса", "Розроб.", "Перев.", "Затв."]
LABELS = ["А", "Б", "В", "Г", "Д", "Е", "A", "B", "C", "D", "E", "F", "А-А", "Б-Б", "A-A", "B-B", "C-C",
          "Вид А", "Вид Б", "VIEW A", "DETAIL C", "SECTION B-B", "Б (2:1)", "Г (5:1)"]


@dataclass
class Annotations:
    lines: list = field(default_factory=list)
    arrows: list = field(default_factory=list)
    texts: list = field(default_factory=list)
    w: int = 0
    h: int = 0
    counts: dict = field(default_factory=dict)

    def to_dict(self):
        return {"texts": [t.to_dict() for t in self.texts],
                "arrows": [[[round(v, 2) for v in p] for p in poly] for poly in self.arrows],
                "counts": self.counts}


# ----------------------------------------------------------------------------- occupancy


class Occupancy:
    """Boolean raster of what is drawn (1 px), with box / segment queries; integral image rebuilt lazily."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.img = Image.new("L", (w, h), 0)
        self.dr = ImageDraw.Draw(self.img)
        self._ii = None

    def line(self, pts, width=1):
        self.dr.line([tuple(p) for p in pts], fill=255, width=max(1, int(round(width))))
        self._ii = None

    def poly(self, pts):
        self.dr.polygon([tuple(p) for p in pts], fill=255)
        self._ii = None

    def ii(self):
        if self._ii is None:
            a = (np.asarray(self.img) > 0).astype(np.int32)
            self._ii = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return self._ii

    def box_free(self, x0, y0, x1, y1, margin=0):
        x0, y0 = int(math.floor(x0 - margin)), int(math.floor(y0 - margin))
        x1, y1 = int(math.ceil(x1 + margin)), int(math.ceil(y1 + margin))
        if x0 < 1 or y0 < 1 or x1 > self.w - 2 or y1 > self.h - 2:
            return False
        ii = self.ii()
        return ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0] == 0

    def poly_free(self, pts, margin=0):
        """Rotated box test: the polygon (grown by margin) covers no drawn pixel and lies inside the canvas."""
        P = np.asarray(pts, float)
        c = P.mean(0)
        P = c + (P - c) * (1 + margin / max(np.linalg.norm(P - c, axis=1).min(), 1e-6))
        if P[:, 0].min() < 1 or P[:, 1].min() < 1 or P[:, 0].max() > self.w - 2 or P[:, 1].max() > self.h - 2:
            return False
        m = Image.new("L", (self.w, self.h), 0)
        ImageDraw.Draw(m).polygon([tuple(p) for p in P], fill=255)
        return not (np.asarray(m) & np.asarray(self.img)).any()

    def seg_free(self, a, b, margin=2.0, skip_a=0.0, skip_b=0.0):
        """No drawn pixel within margin of segment a-b (its first skip_a / last skip_b px are not checked)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = np.linalg.norm(b - a)
        if L < 1e-6:
            return True
        u = (b - a) / L
        n = np.array([-u[1], u[0]])
        t = np.arange(skip_a, L - skip_b + 1e-9, 0.7)
        o = np.arange(-margin, margin + 1e-9, 0.7)
        P = a + t[:, None, None] * u + o[None, :, None] * n
        xi, yi = np.round(P[..., 0]).astype(int).ravel(), np.round(P[..., 1]).astype(int).ravel()
        if xi.size == 0:
            return True
        if xi.min() < 1 or yi.min() < 1 or xi.max() >= self.w - 1 or yi.max() >= self.h - 1:
            return False
        return not (np.asarray(self.img)[yi, xi] > 0).any()


def _line(a, b, role, **kw):
    a, b = [float(a[0]), float(a[1])], [float(b[0]), float(b[1])]
    return {"visible": True, "edge": role, "role": role, "line_type": "continuous", "type": "line",
            "p0": a, "p1": b, "pts": [a, b], "in_gt": True, **kw}


def _arrow(tip, d, L, half):
    """Filled arrowhead polygon: tip, pointing along unit d (towards the tip)."""
    tip, d = np.asarray(tip, float), np.asarray(d, float)
    n = np.array([-d[1], d[0]])
    base = tip - d * L
    return [list(map(float, tip)), list(map(float, base + n * half)), list(map(float, base - n * half))]


def _fmt(v, rng):
    if rng.random() < 0.6 or v >= 100:
        s = f"{v:.0f}"
    else:
        s = f"{v:.1f}"
    if rng.random() < 0.5:
        s = s.replace(".", ",")                  # ISO / ДСТУ decimal comma
    return s


class _Ctx:
    def __init__(self, prims, w, h, rng, cap, font, scale):
        self.rng, self.w, self.h, self.cap, self.font, self.scale = rng, w, h, cap, font, scale
        self.occ = Occupancy(w, h)
        for p in prims:
            if p.get("in_gt"):
                self.occ.line(p["pts"], 2)
        drawn = [p for p in prims if p.get("in_gt")]
        allp = np.array([q for p in drawn for q in p["pts"]], float) if drawn else np.zeros((1, 2))
        self.centre = allp.mean(0)
        self.bbox = (allp.min(0), allp.max(0))
        self.levels = {}
        self.measured = set()
        self.ann = Annotations(w=w, h=h)

    def make_text(self, s, center, angle, kind, cap=None, font=None):
        cap = cap or self.cap * self.rng.uniform(0.92, 1.08)
        font = font or self.font
        return TextItem(s, font, cap, (float(center[0]), float(center[1])), float(angle), kind,
                        text_width(s, font, cap))

    def commit(self, item):
        self.occ.poly(item.corners())
        self.ann.texts.append(item)
        return item

    def text(self, s, center, angle, kind, cap=None, font=None, check=True, margin=1.5):
        """Text item if its box is free (or check=False), committed to the drawing; else None."""
        item = self.make_text(s, center, angle, kind, cap, font)
        if check and not self.occ.poly_free(item.corners(), margin):
            return None
        return self.commit(item)

    def add_line(self, a, b, role, width=1):
        self.ann.lines.append(_line(a, b, role))
        self.occ.line([a, b], width + 1)

    def add_arrow(self, tip, d):
        L = self.cap * self.rng.uniform(0.9, 1.4)
        poly = _arrow(tip, d, L, L * self.rng.uniform(0.14, 0.22))
        self.ann.arrows.append(poly)
        self.occ.poly(poly)
        return L


# ----------------------------------------------------------------------------- dimensions


def _ordered(a, b):
    """End points ordered so the dimension text reads left-to-right or bottom-up; (a, b, unit direction)."""
    u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    if abs(u[0]) < abs(u[1]):
        if a[1] < b[1]:
            a, b, u = b, a, -u
    elif a[0] > b[0]:
        a, b, u = b, a, -u
    return a, b, u


def _draw_dimension(ctx: _Ctx, a, b, a2, b2, length):
    """Dimension of `length` between feature points a, b with the dimension line a2-b2 (extension lines a -> a2,
    b -> b2). False (nothing drawn) if the dimension line or its text would touch the drawing."""
    rng = ctx.rng
    if np.linalg.norm(b2 - a2) < max(3 * ctx.cap, 15):
        return False
    if not ctx.occ.seg_free(a2, b2, margin=2.0):
        return False
    u = (b2 - a2) / np.linalg.norm(b2 - a2)
    gap, ext = rng.uniform(1.0, 3.0), rng.uniform(2.0, 5.0)
    exts = []
    for p, q in ((a, a2), (b, b2)):
        d = q - p
        if np.linalg.norm(d) > gap + 1:
            n = d / np.linalg.norm(d)
            exts.append((p + n * gap, q + n * ext))
    val = _fmt(length * ctx.scale, rng)
    r = rng.random()
    if r < 0.08:
        val = "Ø" + val
    elif r < 0.14:
        val += str(rng.choice(["±0,1", " H7", " h9", "*", "±0.05", " js12"]))
    ang = math.degrees(math.atan2(u[1], u[0]))
    up = np.array([math.sin(math.radians(ang)), -math.cos(math.radians(ang))])
    L = np.linalg.norm(b2 - a2)
    if rng.random() < 0.25:                       # ASME: text in a gap of the dimension line
        if text_width(val, ctx.font, ctx.cap) + 2 * ctx.cap > L * 0.8:
            return False
        c = (a2 + b2) / 2
        it = ctx.make_text(val, c, ang, "dimension")
        if not ctx.occ.poly_free(it.corners(), 1.0):
            return False
        ctx.commit(it)
        g = it.width / 2 + rng.uniform(1.0, 3.0)
        ctx.add_line(a2, c - u * g, "dimension")
        ctx.add_line(c + u * g, b2, "dimension")
    else:                                         # ISO: text above the line; sometimes touching or crossing it
        touch = rng.random() < 0.3
        lift = ctx.cap * 0.5 + (rng.uniform(-0.6, 0.2) * ctx.cap * 0.5 if touch else rng.uniform(1.0, 3.0))
        along = rng.uniform(-0.25, 0.25) * L if rng.random() < 0.3 else 0.0
        it = ctx.make_text(val, (a2 + b2) / 2 + up * lift + u * along, ang, "dimension")
        if not touch and not ctx.occ.poly_free(it.corners(), 0.5):
            return False
        ctx.commit(it)
        ctx.add_line(a2, b2, "dimension")
    for p, q in exts:
        ctx.add_line(p, q, "extension")
    if rng.random() < 0.85:
        ctx.add_arrow(a2, -u)
        ctx.add_arrow(b2, u)
    else:                                         # open arrows: two short lines each
        for tip, d in ((a2, -u), (b2, u)):
            La = ctx.cap * rng.uniform(0.9, 1.3)
            for sgn in (1, -1):
                w_ = np.array([-d[1], d[0]]) * sgn * La * 0.3
                ctx.add_line(tip, tip - d * La + w_, "arrow")
    return True


def _linear_dimension(ctx: _Ctx, p):
    """Aligned dimension of a straight edge, offset to the outside of the part."""
    a, b = np.asarray(p["p0"], float), np.asarray(p["p1"], float)
    L = np.linalg.norm(b - a)
    if L < max(4 * ctx.cap, 20):
        return False
    a, b, u = _ordered(a, b)
    n = np.array([u[1], -u[0]])
    if np.dot((a + b) / 2 - ctx.centre, n) < 0:
        n = -n
    for off in sorted(ctx.rng.uniform(1.6, 4.0, 3) * ctx.cap):
        if _draw_dimension(ctx, a, b, a + n * off, b + n * off, L):
            ctx.ann.counts["aligned"] = ctx.ann.counts.get("aligned", 0) + 1
            return True
    return False


def _ortho_dimension(ctx: _Ctx, pts, horizontal):
    """Horizontal / vertical dimension between two feature points, placed outside the view's bounding box
    (stacked: each new one further out). Extension lines may cross the drawing, as on real drawings."""
    rng = ctx.rng
    k = 0 if horizontal else 1
    lo, hi = ctx.bbox
    for _ in range(8):
        i, j = rng.integers(len(pts), size=2)
        p, q = pts[i], pts[j]
        if rng.random() < 0.3:                    # overall size
            p, q = pts[np.argmin(pts[:, k])], pts[np.argmax(pts[:, k])]
        length = abs(q[k] - p[k])
        key = (k, round(min(p[k], q[k])), round(max(p[k], q[k])))
        if length < max(3 * ctx.cap, 15) or key in ctx.measured:
            continue
        side = int(rng.integers(2))
        lev = ctx.levels.get((k, side), 0)
        off = (lev + 1) * rng.uniform(1.8, 2.6) * ctx.cap
        o = 1 - k
        line_at = lo[o] - off if side == 0 else hi[o] + off
        a2, b2 = p.copy(), q.copy()
        a2[o], b2[o] = line_at, line_at
        a, b, _ = _ordered(p, q)
        a2, b2, _ = _ordered(a2, b2)
        if np.dot(a2 - a, b2 - a) < 0:            # pair the ordered ends correctly
            a, b = b, a
        if np.linalg.norm(a2 - a) > np.linalg.norm(a2 - b):
            a, b = b, a
        if _draw_dimension(ctx, a, b, a2, b2, length):
            ctx.measured.add(key)
            ctx.levels[(k, side)] = lev + 1
            ctx.ann.counts["ortho"] = ctx.ann.counts.get("ortho", 0) + 1
            return True
    return False


def _radial_dimension(ctx: _Ctx, p):
    rng = ctx.rng
    c, r = np.asarray(p["center"], float), float(p["r"])
    if r < 1.5 * ctx.cap:
        return False
    pts = np.asarray(p["pts"], float)
    for _ in range(6):
        q = pts[rng.integers(len(pts))]
        d = q - c
        if np.linalg.norm(d) < 1e-6:
            continue
        d /= np.linalg.norm(d)
        Ll = rng.uniform(1.5, 3.5) * ctx.cap
        k = q + d * Ll
        sgn = 1.0 if d[0] >= 0 else -1.0
        val = ("Ø" if p["type"] == "circle" and rng.random() < 0.7 else "R") + _fmt(
            (2 * r if p["type"] == "circle" else r) * ctx.scale, rng)
        tw = text_width(val, ctx.font, ctx.cap)
        shelf = k + np.array([sgn * (tw + rng.uniform(1, 3)), 0.0])
        if not (ctx.occ.seg_free(q + d * 2, k, 1.5) and ctx.occ.seg_free(k, shelf, 1.5)):
            continue
        tc = (k + shelf) / 2 + np.array([0.0, -(ctx.cap * 0.5 + rng.uniform(1.0, 2.5))])
        if ctx.text(val, tc, 0.0, "dimension") is None:
            continue
        ctx.add_line(q, k, "leader")
        ctx.add_line(k, shelf, "leader")
        ctx.add_arrow(q, -d)
        ctx.ann.counts["radial"] = ctx.ann.counts.get("radial", 0) + 1
        return True
    return False


def _free_text(ctx: _Ctx, s, kind, tries=40, near=None, cross_p=0.0):
    """Text somewhere free (near a point if given); with cross_p, sometimes over the drawing on purpose."""
    rng = ctx.rng
    cap = ctx.cap * (rng.uniform(1.1, 1.6) if kind == "label" else rng.uniform(0.85, 1.1))
    w_ = text_width(s, ctx.font, cap)
    if rng.random() < cross_p:                    # crosses lines: placed anywhere inside the canvas
        c = (rng.uniform(w_ / 2 + 3, ctx.w - w_ / 2 - 3), rng.uniform(cap + 3, ctx.h - cap - 3))
        it = ctx.text(s, c, 0.0, kind, cap=cap, check=False)
        ctx.ann.counts["crossing"] = ctx.ann.counts.get("crossing", 0) + 1
        return it
    for _ in range(tries):
        if near is not None:
            c = np.asarray(near) + rng.normal(0, 3 * cap, 2)
        else:
            c = (rng.uniform(w_ / 2 + 3, max(w_ / 2 + 4, ctx.w - w_ / 2 - 3)),
                 rng.uniform(cap + 3, max(cap + 4, ctx.h - cap - 3)))
        it = ctx.text(s, c, 0.0, kind, cap=cap, margin=2.0)
        if it is not None:
            return it
    return None


# ----------------------------------------------------------------------------- hatching


def hatch_regions(prims, w, h, rng, max_regions=3, ss=4, min_area=300, max_frac=0.3):
    """Section hatching: closed regions between the drawn lines (background components not touching the border),
    filled with parallel thin lines at 45 / 135 degrees (sometimes 30 / 60). Lines end on the region border
    (found at ss x resolution, so the ends are within about 1/ss px of the contour line's centre)."""
    from scipy import ndimage
    W, H = w * ss, h * ss
    img = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(img)
    for p in prims:
        if p.get("in_gt"):
            dr.line([(x * ss, y * ss) for x, y in p["pts"]], fill=255, width=max(2, ss))
    free = np.asarray(img) == 0
    lab, nlab = ndimage.label(free)
    if nlab < 2:
        return []
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    area = ndimage.sum(free, lab, index=np.arange(1, nlab + 1)) / ss ** 2
    cand = [k + 1 for k in range(nlab) if k + 1 not in border and min_area <= area[k] <= max_frac * w * h]
    if not cand:
        return []
    rng.shuffle(cand)
    out = []
    slices = ndimage.find_objects(lab)
    for k in cand[:int(rng.integers(1, max_regions + 1))]:
        ang = math.radians(rng.choice([45, 135, 45, 135, 30, 60]))
        sp = rng.uniform(5.0, 12.0)
        d = np.array([math.cos(ang), -math.sin(ang)])            # hatch direction (image y down)
        nrm = np.array([-d[1], d[0]])
        sl = slices[k - 1]
        y0, y1, x0, x1 = sl[0].start / ss, sl[0].stop / ss, sl[1].start / ss, sl[1].stop / ss
        corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        o = corners @ nrm
        diag = math.hypot(x1 - x0, y1 - y0)
        mid = corners.mean(0)
        phase = rng.uniform(0, sp)
        for off in np.arange(o.min() + phase, o.max(), sp):
            base = mid + nrm * (off - mid @ nrm)
            t = np.arange(-diag, diag, 1.0 / ss)
            P = base + t[:, None] * d
            xi, yi = np.round(P[:, 0] * ss).astype(int), np.round(P[:, 1] * ss).astype(int)
            ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            inside = np.zeros(len(t), bool)
            inside[ok] = lab[yi[ok], xi[ok]] == k
            if not inside.any():
                continue
            e = np.diff(np.concatenate([[0], inside.astype(int), [0]]))
            for s_, t_ in zip(np.where(e == 1)[0], np.where(e == -1)[0] - 1):
                if (t_ - s_) / ss < 2.0:
                    continue
                ext = 0.5 + 0.5 / ss                              # from the ink edge to the contour line's centre
                a, b = P[s_] - d * ext, P[t_] + d * ext
                out.append(_line(a, b, "hatch"))
    return out


# ----------------------------------------------------------------------------- title block


def title_block(ctx: _Ctx):
    """A simplified title block in the bottom-right corner: the canvas grows to make room for it."""
    rng = ctx.rng
    cap = ctx.cap * rng.uniform(0.8, 1.0)
    cw = [rng.uniform(4, 7) * cap for _ in range(int(rng.integers(3, 6)))]
    rh = rng.uniform(1.8, 2.4) * cap
    nrows = int(rng.integers(2, 5))
    W, H = sum(cw), rh * nrows
    pad = rng.uniform(4, 10)
    w_new = int(math.ceil((ctx.w + W + 2 * pad) / 8) * 8) if rng.random() < 0.5 else ctx.w
    if w_new == ctx.w and W + 2 * pad > ctx.w * 0.9:
        return False
    h_new = int(math.ceil((ctx.h + H + 2 * pad) / 8) * 8)
    x1, y1 = w_new - pad, h_new - pad
    x0, y0 = x1 - W, y1 - H
    ctx.w, ctx.h, ctx.ann.w, ctx.ann.h = w_new, h_new, w_new, h_new
    old = ctx.occ.img
    ctx.occ = Occupancy(w_new, h_new)
    ctx.occ.img.paste(old, (0, 0))
    ctx.occ.dr = ImageDraw.Draw(ctx.occ.img)
    for (a, b) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        ctx.add_line(a, b, "frame")
    for r in range(1, nrows):
        ctx.add_line((x0, y0 + r * rh), (x1, y0 + r * rh), "frame")
    xs = np.cumsum([x0] + cw)[1:-1]
    for x in xs:
        ctx.add_line((x, y0), (x, y1), "frame")
    cells = [(xa, xb) for xa, xb in zip(np.concatenate([[x0], xs]), np.concatenate([xs, [x1]]))]
    for r in range(nrows):
        for xa, xb in cells:
            if rng.random() < 0.7:
                s = rng.choice(NOTES[-12:] + ["ДСТУ", "1:1", "Арк. 2", "КПІ", "ІС-51мп", "A3", "12.04"])
                tw = text_width(s, ctx.font, cap)
                if tw < (xb - xa) - 2:
                    ctx.text(s, ((xa + xb) / 2, y0 + (r + 0.5) * rh), 0.0, "title", cap=cap, check=False)
    ctx.ann.counts["title_block"] = 1
    return True


# ----------------------------------------------------------------------------- all


def annotate(prims, w, h, rng: np.random.Generator, dims=(1, 10), radial_p=0.6, label_p=0.5, notes=(0, 4),
             hatch_p=0.35, title_p=0.2, cross_p=0.15, cap_range=(5.0, 12.0)):
    """Annotations for one view. rng: numpy Generator (its draws make the drawing reproducible)."""
    fl = fonts()
    if not fl:
        raise RuntimeError("no fonts found in " + ", ".join(FONT_DIRS))
    font = fl[int(rng.integers(len(fl)))]
    cap = float(np.exp(rng.uniform(np.log(cap_range[0]), np.log(cap_range[1]))))
    ext = max(np.ptp(np.array([q for p in prims for q in p["pts"]]), axis=0).max(), 1.0)
    scale = float(rng.choice([1, 2, 5, 10, 20, 50, 100, 200])) / ext * rng.uniform(0.5, 2.0)
    ctx = _Ctx(prims, w, h, rng, cap, font, scale)
    drawn = [p for p in prims if p.get("in_gt") and p.get("visible")]
    # hatching first: its lines are part of the occupancy for the text placed after
    if rng.random() < hatch_p:
        hl = hatch_regions(prims, w, h, rng)
        for ln in hl:
            ctx.ann.lines.append(ln)
            ctx.occ.line(ln["pts"], 2)
        ctx.ann.counts["hatch_lines"] = len(hl)
    lines = [p for p in drawn if p["type"] == "line"]
    rng.shuffle(lines)
    feat = np.array([q for p in drawn for q in (p["pts"][0], p["pts"][-1])] +
                    [p["center"] for p in drawn if p["type"] in ("circle", "arc")], float)
    n_dim = int(rng.integers(dims[0], dims[1] + 1))
    placed, li = 0, 0
    for _ in range(3 * n_dim):
        if placed >= n_dim:
            break
        if rng.random() < 0.65 and len(feat) >= 2:
            placed += _ortho_dimension(ctx, feat, bool(rng.random() < 0.5))
        elif li < len(lines):
            placed += _linear_dimension(ctx, lines[li])
            li += 1
    circ = [p for p in drawn if p["type"] in ("circle", "arc")]
    rng.shuffle(circ)
    for p in circ[:int(rng.integers(0, 4))]:
        if rng.random() < radial_p:
            _radial_dimension(ctx, p)
    if rng.random() < label_p:
        _free_text(ctx, str(rng.choice(LABELS)), "label", near=(ctx.centre[0], ctx.centre[1] - 0.3 * h))
    for _ in range(int(rng.integers(notes[0], notes[1] + 1))):
        _free_text(ctx, str(rng.choice(NOTES)), "note", cross_p=cross_p)
    if rng.random() < title_p:
        title_block(ctx)
    ctx.ann.counts["texts"] = len(ctx.ann.texts)
    ctx.ann.counts["font"] = Path(font).name
    ctx.ann.counts["cap"] = round(cap, 2)
    return ctx.ann
