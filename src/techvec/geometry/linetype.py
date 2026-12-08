"""
Line type of a fitted primitive from the ink along it: continuous / dashed / dash-dot / dash-dot-dot.

    lt = classify_profile(ink_profile(gray, pts_px, r), step)      # one primitive, image pixels
    lt.kind, lt.dash, lt.gap, lt.period                            # px of the input image

1. Profile: the curve is sampled every `step` px; at each sample the darkest ink within +-r across the curve
   (r covers the fitting tolerance and half the stroke width, so a primitive slightly off the stroke still reads it).
2. On / off runs (threshold at half the typical ink of the curve). Off runs at the two ends are dropped (the
   primitive may overshoot the stroke), off runs inside of at least `min_gap` px are gaps.
3. No gap -> continuous. Otherwise the on runs are dashes or dots (dot = much shorter than the median dash); the
   number of dots between two dashes gives dashed (0), dash-dot (1), dash-dot-dot (2). Fewer than `min_gaps` gaps
   is too little evidence: "uncertain" (a neighbour on the same stroke decides, see classify_pieces).
   Optional, off by default (None): a regularity check, robust coefficient of variation of the long dashes
   <= max_cv_dash, of the gaps <= max_cv_gap (robust so that dashes merged where the line crosses another one do not
   count), else continuous. Off because it lost more drawn patterns than it removed false ones.
4. Period by autocorrelation of the on / off signal (first peak after the first zero crossing): the repetition
   frequency, independent of how the runs were cut.
5. Mixed: a dashed extension line often continues a solid edge in line with it, and the networks join both into
   one primitive. A drawn dash is shorter than its period, so an on run longer than two periods is a solid stretch:
   the profile is cut there, every other piece classified again, and the primitive is split with it
   (LineType.parts, classify_pieces).

Standard patterns (ISO 128-2 types 02 / 04 / 05; DXF DASHED, DASHDOT, DIVIDE) fix the shape of the pattern, not its
size, which depends on the drawing scale: DXF gets the name and a line type scale = measured dash / pattern dash.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage

PATTERNS = ("dashed", "dashdot", "dashdotdot")

# DXF line type per kind and the length of its dash in the pattern (ezdxf standard line types)
DXF_LINETYPES = {"dashed": ("DASHED", 1.27), "dashdot": ("DASHDOT", 2.54), "dashdotdot": ("DIVIDE", 2.54)}


@dataclass
class LineType:
    kind: str = "continuous"      # continuous / dashed / dashdot / dashdotdot / uncertain
    dash: float = 0.0             # median dash length, px
    gap: float = 0.0              # median gap length, px
    period: float = 0.0           # autocorrelation period, px (0 = none found)
    gaps: int = 0                 # number of interior gaps
    coverage: float = 1.0         # share of the profile (ends trimmed) that is ink
    parts: list = None            # mixed: [(f0, f1, LineType)] as fractions of the length

    def to_dict(self):
        return asdict(self)


def resample_px(pts, step):
    pts = np.asarray(pts, float)
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(d)])
    if s[-1] < 1e-9:
        return pts[:1]
    t = np.arange(0, s[-1] + 1e-9, step)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], 1)


def ink_profile(ink, P, r, dr=0.5):
    """ink: (H, W) float in [0, 1] (1 = black); P: points along the curve (x, y), evenly spaced.
    -> darkest ink within +-r along the normal at every point."""
    if len(P) < 2:
        return np.zeros(len(P))
    tg = np.gradient(P, axis=0)
    tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-tg[:, 1], tg[:, 0]], 1)
    offs = np.arange(-r, r + 1e-9, dr)
    Q = P[:, None, :] + offs[None, :, None] * nrm[:, None, :]
    v = ndimage.map_coordinates(ink, [Q[..., 1].ravel() - 0.5, Q[..., 0].ravel() - 0.5], order=1, mode="constant")
    return v.reshape(len(P), len(offs)).max(1)


def _runs(on):
    """Boolean array -> list of (state, start, length) in samples."""
    if not len(on):
        return []
    ch = np.nonzero(np.diff(on.astype(np.int8)))[0] + 1
    starts = np.r_[0, ch]
    ends = np.r_[ch, len(on)]
    return [(bool(on[a]), int(a), int(b - a)) for a, b in zip(starts, ends)]


def period_autocorr(on, min_lag):
    x = on.astype(float) - on.mean()
    n = len(x)
    if n < 2 * min_lag + 2 or not x.any():
        return 0.0
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac /= ac[0] if ac[0] > 0 else 1
    neg = np.nonzero(ac < 0)[0]
    if not len(neg):
        return 0.0
    k0 = max(int(neg[0]), min_lag)
    if k0 >= n // 2:
        return 0.0
    k = k0 + int(np.argmax(ac[k0:n // 2 + 1]))
    return float(k) if ac[k] > 0.2 else 0.0


def robust_cv(x):
    """Spread relative to the median (1.4826 MAD / median): a few dashes merged at line crossings do not count."""
    med = float(np.median(x))
    return 1.4826 * float(np.median(np.abs(x - med))) / max(med, 1e-9)


def classify_profile(prof, step, min_gap=1.0, min_gaps=2, dot_ratio=0.35, max_cv_dash=None, max_cv_gap=None,
                     thr=None, solid_periods=3.0, split=True):
    """Defaults chosen on the training labels (techvec linetypes --tune on data/abc_ds_v2, 300 views): the
    regularity checks (max_cv_*) cost more recall than they save false alarms and are off (None)."""
    if len(prof) < 3:
        return LineType()
    if thr is None:
        thr = 0.5 * max(np.percentile(prof, 90), 0.2)
    kw = dict(min_gap=min_gap, min_gaps=min_gaps, dot_ratio=dot_ratio, max_cv_dash=max_cv_dash,
              max_cv_gap=max_cv_gap, thr=thr, solid_periods=solid_periods)
    on = prof >= thr
    runs = _runs(on)
    while runs and not runs[0][0]:          # overshoot past the stroke ends
        runs = runs[1:]
    while runs and not runs[-1][0]:
        runs = runs[:-1]
    if not runs:
        return LineType(kind="continuous", coverage=0.0)
    lo, hi = runs[0][1], runs[-1][1] + runs[-1][2]
    core = on[lo:hi]
    gaps = [r for r in runs if not r[0] and r[2] * step >= min_gap]
    cov = float(core.mean()) if len(core) else 1.0
    if not gaps:
        return LineType(kind="continuous", coverage=cov)
    # on runs split by real gaps (tiny off runs below min_gap are noise inside a dash)
    dashes, spans, cur, start = [], [], 0, runs[0][1]
    for state, a, n in runs:
        if not state and n * step >= min_gap:
            dashes.append(cur)
            spans.append((start, a))
            cur, start = 0, a + n
        else:
            cur += n
    dashes.append(cur)
    spans.append((start, runs[-1][1] + runs[-1][2]))
    dl = np.array(dashes, float) * step
    inner = dl[1:-1] if len(dl) > 2 else dl          # the first and last dash may be cut by the primitive's ends
    # dash / dot split relative to the upper quartile, not the maximum: a dash merged with the next one where the
    # line crosses another stroke must not turn the ordinary dashes into "dots"
    ref = float(np.percentile(inner, 75)) if len(inner) else 0.0
    long_med = float(np.median(inner[inner >= dot_ratio * ref])) if len(inner) else 0.0
    is_dot = dl < dot_ratio * long_med
    period = period_autocorr(core, max(2, int(round(min_gap / step))))
    lt = LineType(dash=long_med, gap=float(np.median([g[2] for g in gaps]) * step), period=period * step,
                  gaps=len(gaps), coverage=cov)
    if len(gaps) < min_gaps:
        lt.kind = "uncertain"
        return lt
    long_inner = inner[inner >= dot_ratio * long_med] if len(inner) else inner
    g = np.array([r[2] for r in gaps], float)
    if (max_cv_dash is not None and len(long_inner) >= 3 and robust_cv(long_inner) > max_cv_dash) or \
            (max_cv_gap is not None and len(g) >= 3 and robust_cv(g) > max_cv_gap):
        lt.kind = "continuous"           # irregular: a broken or faint line, not a drawn pattern
        return lt
    # solid stretches: a drawn dash is shorter than its period, so an on run longer than solid_periods periods is
    # solid line (an edge continued by a dashed extension line, or two edges with a gap). The profile is cut there
    # and every remaining piece must show its own pattern (at least min_gaps gaps).
    per = lt.period if lt.period > 0 else float(np.median(dl)) + lt.gap
    solid = [i for i in range(len(dl)) if dl[i] > solid_periods * per]
    if solid:
        if not split:
            lt.kind = "continuous"
            return lt
        n = len(prof)
        cuts = [0]
        for i in solid:
            cuts += list(spans[i])
        cuts.append(n)
        parts = []
        for j in range(0, len(cuts) - 1):
            a0, a1 = cuts[j], cuts[j + 1]
            if a1 - a0 < 2:
                continue
            if j % 2 == 1:                            # a solid stretch
                parts.append((a0 / n, a1 / n, LineType(kind="continuous")))
            else:
                q = classify_profile(prof[max(a0 - 1, 0):min(a1 + 1, n)], step, split=False, **kw)
                if q.kind == "uncertain":
                    q.kind = "continuous"
                parts.append((a0 / n, a1 / n, q))
        merged = []
        for f0, f1, q in parts:                       # neighbours of the same kind -> one part
            if merged and merged[-1][2].kind == q.kind == "continuous":
                merged[-1] = (merged[-1][0], f1, merged[-1][2])
            else:
                merged.append((f0, f1, q))
        if any(q.kind != "continuous" for _, _, q in merged):
            return LineType(kind="mixed", dash=lt.dash, gap=lt.gap, period=lt.period, gaps=lt.gaps,
                            coverage=cov, parts=merged)
        return LineType(kind="continuous", coverage=cov)
    # dots between consecutive long dashes
    idx = np.nonzero(~is_dot)[0]
    between = [int(is_dot[a + 1:b].sum()) for a, b in zip(idx[:-1], idx[1:])]
    k = int(np.median(between)) if between else 0
    lt.kind = {0: "dashed", 1: "dashdot"}.get(k, "dashdotdot")
    if k:                                             # gap between dash and dot, not dash to dash
        lt.gap = float(np.median([g[2] for g in gaps]) * step)
    return lt


def classify_curve(ink, pts_px, r, step=0.5, **kw):
    P = resample_px(pts_px, step)
    return classify_profile(ink_profile(ink, P, r), step, **kw)


def split_piece(m, Q, f0, f1):
    """The part of a piece between length fractions f0 < f1 (lines and arcs exactly, cubics by de Casteljau at the
    parameters of those fractions)."""
    from techvec.geometry.primitives import bez
    a, b = Q[0], Q[-1]
    if m["type"] == "L":
        return {"type": "L"}, np.array([a + f0 * (b - a), a + f1 * (b - a)])
    if m["type"] == "A":
        a0 = m["a0"] + f0 * m["span"]
        span = (f1 - f0) * m["span"]
        c, r = m["c"], m["r"]
        pa = c + r * np.array([math.cos(a0), math.sin(a0)])
        pb = c + r * np.array([math.cos(a0 + span), math.sin(a0 + span)])
        return {**m, "a0": a0, "span": span}, np.array([pa, pb])
    c = m["ctrl"]
    t = np.linspace(0, 1, 200)
    B = bez(c, t)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(B, axis=0), axis=1))])
    t0, t1 = np.interp([f0 * L[-1], f1 * L[-1]], L, t)
    from techvec.geometry.prim_graph import de_casteljau
    _, right = de_casteljau(c, t0)
    tt = (t1 - t0) / max(1 - t0, 1e-12)
    left, _ = de_casteljau(right, tt)
    return {**m, "ctrl": left}, np.array([left[0], left[-1]])


def classify_pieces(all_pieces, ink, s, r, step=0.5, known=None, **kw):
    """Fitted primitives (geometry.fit format, canvas units; s = canvas units per image px) -> (pieces, line types
    with the same nesting). Every piece is classified from its own profile (a piece in which the type changes, a
    solid edge continued by a dashed extension line, is split there); a piece that comes out continuous takes the
    pattern of its stroke when the profile along all pieces of the stroke shows one there (a dashed line fitted as
    several short pieces has too little pattern per piece). known: line types already decided for a stroke
    (geometry.dashes), kept."""
    from techvec.geometry.fit import is_circle
    from techvec.geometry.primitives import arc_samples, bez
    out_p, out_l = [], []
    for si, pieces in enumerate(all_pieces):
        if known is not None and known[si] and known[si][0] is not None:
            out_p.append(pieces)
            out_l.append(known[si])
            continue
        if is_circle(pieces):
            m = pieces[0][1]
            P = arc_samples(m["c"], m["r"], 0.0, 2 * np.pi, max(16, int(2 * np.pi * m["r"] / s / step)))
            lt = classify_curve(ink, P / s, r, step, split=False, **kw)
            out_p.append(pieces)
            out_l.append([lt if lt.kind != "uncertain" else LineType()])
            continue
        # the whole stroke at once: a dashed line is often fitted as several short pieces (junctions, corners),
        # each with too little pattern of its own; the stroke profile has it, and a change of type along the
        # stroke (dashed edge running into a solid one) is found by the same split as inside one primitive
        Ps = []
        for m, Q in pieces:
            a_, b_ = Q[0], Q[-1]
            if m["type"] == "L":
                P = np.array([a_, b_])
            elif m["type"] == "A":
                P = arc_samples(m["c"], m["r"], m["a0"], m["span"], max(8, int(abs(m["span"]) * m["r"] / s)))
            else:
                P = bez(m["ctrl"], np.linspace(0, 1, max(8, int(np.linalg.norm(b_ - a_) / s) + 2)))
            Ps.append(resample_px(P / s, step))
        prof = np.concatenate([ink_profile(ink, P, r) for P in Ps])
        bounds = np.cumsum([0] + [len(P) for P in Ps]) / max(len(prof), 1)
        lt = classify_profile(prof, step, **kw)
        if lt.kind == "mixed":
            parts = lt.parts
        else:
            parts = [(0.0, 1.0, lt if lt.kind != "uncertain" else LineType())]
        stroke_kind = []                              # second opinion per piece from the stroke profile
        for i in range(len(pieces)):
            g0, g1 = bounds[i], bounds[i + 1]
            over = [(min(f1, g1) - max(f0, g0), q) for f0, f1, q in parts if min(f1, g1) - max(f0, g0) > 0]
            stroke_kind.append(max(over, key=lambda x: x[0])[1] if over else LineType())
        new_p, lts = [], []
        for i, (m, Q) in enumerate(pieces):
            q_piece = classify_profile(ink_profile(ink, Ps[i], r), step, **kw)
            if q_piece.kind == "mixed":
                for f0, f1, q in q_piece.parts:
                    new_p.append(split_piece(m, Q, f0, f1))
                    lts.append(q)
                continue
            if q_piece.kind in PATTERNS:
                q = q_piece
            elif stroke_kind[i].kind in PATTERNS:
                q = LineType(**{**stroke_kind[i].to_dict(), "parts": None})
            else:
                q = q_piece if q_piece.kind != "uncertain" else LineType()
            new_p.append((m, Q))
            lts.append(q)
        for i, lt in enumerate(lts):                  # an uncertain piece next to a patterned one on its stroke
            if lt.kind == "uncertain":
                nb = [lts[j] for j in (i - 1, i + 1) if 0 <= j < len(lts) and lts[j].kind in PATTERNS]
                lt.kind = nb[0].kind if nb else "continuous"
        out_p.append(new_p)
        out_l.append(lts)
    return out_p, out_l


def ink_from_image(pil):
    from techvec.io.image import to_gray
    return 1.0 - np.asarray(to_gray(pil), float) / 255.0
