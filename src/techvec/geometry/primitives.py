"""Fitting of line / circular arc / cubic Bezier to a point sequence, model choice by BIC."""
from __future__ import annotations

from scipy.spatial import cKDTree
import math
import numpy as np


def resample(pts, step):
    """Uniform resampling of a polyline with step `step` (the ends are kept)."""
    pts = np.asarray(pts, float)
    if len(pts) < 2:
        return pts
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(d)])
    L = s[-1]
    if L < 1e-9:
        return pts[:1]
    n = max(2, int(round(L / step)) + 1)
    t = np.linspace(0, L, n)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], 1)


def poly_len(pts):
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0


def seg_dist(P, a, b):
    """Distance of the points P to the segment ab."""
    ab = b - a
    L2 = float(ab @ ab)
    if L2 < 1e-12:
        return np.linalg.norm(P - a, axis=1)
    t = np.clip(((P - a) @ ab) / L2, 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def n_samples(L, step, n_pts):
    """Samples of a curve: by its length, but at most ~4 per data point (memory guard)."""
    return int(min(max(16, L / step + 1), 4 * n_pts + 16))


def bez(c, t):
    t = t[:, None]
    mt = 1 - t
    return mt ** 3 * c[0] + 3 * mt ** 2 * t * c[1] + 3 * mt * t ** 2 * c[2] + t ** 3 * c[3]


def two_sided(P, C):
    """(distances of the points P to the curve C (samples), max distance of the curve samples to P).

    Small sets: the full matrix (faster); large ones: a KD-tree (memory O(n), not O(n·m))."""
    if len(P) * len(C) <= 250_000:
        # = np.linalg.norm(P[:, None] - C[None], axis=2) bit for bit (norm computes sqrt(dx*dx + dy*dy)),
        # without the (n, m, 2) temporary
        dx = P[:, None, 0] - C[None, :, 0]
        dy = P[:, None, 1] - C[None, :, 1]
        D = np.sqrt(dx * dx + dy * dy)
        return D.min(1), float(D.min(0).max())
    d, _ = cKDTree(C).query(P)
    back, _ = cKDTree(P).query(C)
    return d, float(back.max())


def fit_line(P, a, b, step):
    d = seg_dist(P, a, b)
    return {"type": "L", "k": 0, "d": d, "back": 0.0}


def arc_geom(c, r, a, b, pm):
    """Angles of the arc a -> b through pm: (a0, signed span)."""
    a0 = math.atan2(a[1] - c[1], a[0] - c[0])
    am = math.atan2(pm[1] - c[1], pm[0] - c[0])
    a1 = math.atan2(b[1] - c[1], b[0] - c[0])
    tw = 2 * math.pi
    d1, d2 = (am - a0) % tw, (a1 - a0) % tw
    if d1 < d2:          # positive direction (clockwise in SVG coordinates)
        span = d2 if d2 > 1e-9 else tw
    else:
        span = -((tw - d2) % tw or tw)
    return a0, span


def arc_samples(c, r, a0, span, n):
    t = a0 + span * np.linspace(0, 1, n)
    return np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)], 1)


def fit_arc(P, a, b, step, max_r=1e5):
    """Circular arc through the fixed ends a, b: one free parameter (λ in the family of circles through a, b),
    algebraic least squares; the middle point of the arc decides on which side it runs."""
    if len(P) < 4:
        return None
    x, y = P[:, 0], P[:, 1]
    C0 = (x - a[0]) * (x - b[0]) + (y - a[1]) * (y - b[1])          # circle with diameter ab
    n = np.array([a[1] - b[1], b[0] - a[0]])                          # line through a, b
    Lp = n[0] * (x - a[0]) + n[1] * (y - a[1])
    den = float(Lp @ Lp)
    if den < 1e-12:
        return None
    lam = -float(C0 @ Lp) / den
    # C0 + lam*L = x²+y² + Dx + Ey + F
    D = -(a[0] + b[0]) + lam * n[0]
    E = -(a[1] + b[1]) + lam * n[1]
    c = np.array([-D / 2, -E / 2])
    r = float(np.linalg.norm(a - c))
    if not np.isfinite(r) or r > max_r:
        return None
    pm = P[len(P) // 2]
    a0, span = arc_geom(c, r, a, b, pm)
    L = abs(span) * r
    if not np.isfinite(L) or L > 4 * poly_len(P) + 10 * step:   # degenerate, or "the long way round"
        return None
    S = arc_samples(c, r, a0, span, n_samples(L, step, len(P)))
    d, back = two_sided(P, S)
    return {"type": "A", "k": 1, "c": c, "r": r, "a0": a0, "span": span, "d": d, "back": back}


def fit_circle_free(P):
    """Free circle (Kåsa) for closed strokes."""
    x, y = P[:, 0], P[:, 1]
    A = np.stack([x, y, np.ones_like(x)], 1)
    rhs = -(x * x + y * y)
    try:
        (D, E, F), *_ = np.linalg.lstsq(A, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return None
    c = np.array([-D / 2, -E / 2])
    r2 = c @ c - F
    if r2 <= 0:
        return None
    r = math.sqrt(r2)
    d = np.abs(np.linalg.norm(P - c, axis=1) - r)
    ang = np.sort(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))
    if np.diff(np.r_[ang, ang[0] + 2 * np.pi]).max() > 0.5 * np.pi:    # a flat loop (there and back along one line)
        return None                                                    # lies on a huge circle it does not go round
    return {"type": "O", "k": 3, "c": c, "r": r, "d": d, "back": float(d.max())}


def fit_cubic(P, a, b, step, iters=30):
    """Cubic Bezier with fixed ends: least squares for the two control points + reparametrisation."""
    m = len(P)
    if m < 5:
        return None
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    if s[-1] < 1e-9:
        return None
    t = s / s[-1]
    ctrl = None
    for _ in range(iters):
        mt = 1 - t
        b0, b1, b2, b3 = mt ** 3, 3 * mt ** 2 * t, 3 * mt * t ** 2, t ** 3
        M = np.stack([b1, b2], 1)
        R = P - b0[:, None] * a - b3[:, None] * b
        try:
            X, *_ = np.linalg.lstsq(M, R, rcond=None)
        except np.linalg.LinAlgError:
            return None
        ctrl = np.array([a, X[0], X[1], b])
        # Newton step: t <- t - (B-P)·B' / (B'·B' + (B-P)·B'')
        Bt = bez(ctrl, t)
        d1 = 3 * ((1 - t)[:, None] ** 2 * (ctrl[1] - ctrl[0]) + 2 * ((1 - t) * t)[:, None] * (ctrl[2] - ctrl[1])
                  + t[:, None] ** 2 * (ctrl[3] - ctrl[2]))
        d2 = 6 * ((1 - t)[:, None] * (ctrl[2] - 2 * ctrl[1] + ctrl[0]) + t[:, None] * (ctrl[3] - 2 * ctrl[2] + ctrl[1]))
        diff = Bt - P
        num = (diff * d1).sum(1)
        den = (d1 * d1).sum(1) + (diff * d2).sum(1)
        t_new = np.clip(t - np.where(np.abs(den) > 1e-12, num / den, 0), 0, 1)
        t_new[0], t_new[-1] = 0.0, 1.0
        t_new = np.maximum.accumulate(t_new)        # the parameter along the curve does not decrease
        if np.abs(t_new - t).max() < 1e-4:
            t = t_new
            break
        t = t_new
    if ctrl is None or not np.all(np.isfinite(ctrl)):
        return None
    L = poly_len(ctrl)
    if L > 4 * poly_len(P) + 10 * step:      # the control points ran away: an ill-conditioned fit
        return None
    S = bez(ctrl, np.linspace(0, 1, n_samples(L, step, len(P))))
    d, back = two_sided(P, S)
    return {"type": "C", "k": 4, "ctrl": ctrl, "d": d, "back": back}


def bic(model, sigma2):
    d = model["d"]
    n = len(d)
    rss = float(d @ d)
    return n * math.log(max(rss / n, sigma2)) + model["k"] * math.log(max(n, 2))


class Fitter:
    def __init__(self, tol, step, sigma, min_len, max_depth=14, select="bic"):
        """select: "bic" (default) or "simplest" (ablation without BIC: the model with the fewest parameters
        within tol, merges accepted on tol alone, no BIC-driven split of a Bezier into line + arc)."""
        self.tol, self.step, self.sigma2 = tol, step, sigma * sigma
        self.min_len, self.max_depth = min_len, max_depth
        self.select = select

    def best(self, P, allow=("L", "A", "C")):
        """The best model by BIC among those within tol (or None)."""
        a, b = P[0], P[-1]
        cands = []
        if "L" in allow:
            cands.append(fit_line(P, a, b, self.step))
        if "A" in allow:
            m = fit_arc(P, a, b, self.step)
            if m is not None:
                cands.append(m)
        if "C" in allow:
            m = fit_cubic(P, a, b, self.step)
            if m is not None:
                cands.append(m)
        ok = [m for m in cands if m["d"].max() <= self.tol and m["back"] <= self.tol * 1.5]
        if not ok:
            return None
        if self.select == "simplest":
            return min(ok, key=lambda m: (m["k"], float(m["d"] @ m["d"])))
        return min(ok, key=lambda m: bic(m, self.sigma2))

    def fit(self, P, depth=0):
        """Recursive split: returns a list of (model, P)."""
        if len(P) < 3 or poly_len(P) < self.min_len:
            return [(fit_line(P, P[0], P[-1], self.step), P)]
        m = self.best(P)
        if m is not None and m["type"] == "C" and depth < self.max_depth and self.select == "bic":
            sp = self.simple_split(P, bic(m, self.sigma2))
            if sp is not None:          # "line + arc" explains it better than one Bezier
                return self.fit(P[: sp + 1], depth + 1) + self.fit(P[sp:], depth + 1)
        if m is not None or depth >= self.max_depth:
            return [(m or self._fallback(P), P)]
        # split at the point farthest from the chord (at a corner: the corner itself)
        dc = seg_dist(P, P[0], P[-1])
        i = int(np.argmax(dc[2:-2])) + 2 if len(P) > 6 else len(P) // 2
        if dc[i] < 1e-9:
            i = len(P) // 2
        return self.fit(P[: i + 1], depth + 1) + self.fit(P[i:], depth + 1)

    def simple_split(self, P, bic_single):
        """Find a point where the piece splits into two simpler primitives (L/A) with a lower total BIC."""
        n = len(P)
        if n < 10:
            return None
        pen = 2 * math.log(n)                   # penalty for the extra node (its 2 coordinates)
        best_i, best_b = None, bic_single
        for i in range(3, n - 3, max(1, n // 24)):
            m1 = self.best(P[: i + 1], ("L", "A"))
            if m1 is None:
                continue
            m2 = self.best(P[i:], ("L", "A"))
            if m2 is None:
                continue
            b = bic(m1, self.sigma2) + bic(m2, self.sigma2) + pen
            if b < best_b:
                best_i, best_b = i, b
        return best_i

    def _fallback(self, P):
        m = fit_cubic(P, P[0], P[-1], self.step)
        return m if m is not None else fit_line(P, P[0], P[-1], self.step)

    def fit_type(self, Q, t):
        a, b = Q[0], Q[-1]
        if t == "L":
            return fit_line(Q, a, b, self.step)
        if t == "A":
            return fit_arc(Q, a, b, self.step)
        return fit_cubic(Q, a, b, self.step)

    def relax(self, P, bps, types, radius, iters=3):
        """Relaxation of the boundaries between pieces: every inner boundary moves within ±radius points
        to where the total error (RSS) of the two neighbouring primitives (of the same type) is lowest.
        The cost of a piece (i0, i1, type) is deterministic, so it is cached: neighbouring boundaries and repeated
        passes recomputed the same fits."""
        cache = {}

        def cost(i0, i1, t):
            key = (i0, i1, t)
            if key not in cache:
                cache[key] = _cost(i0, i1, t)
            return cache[key]

        def _cost(i0, i1, t):
            if i1 - i0 < 2:
                return math.inf
            m = self.fit_type(P[i0:i1 + 1], t)
            if m is None or m["d"].max() > self.tol or m["back"] > 1.5 * self.tol:
                return math.inf
            return float(m["d"] @ m["d"])
        bps = list(bps)
        for _ in range(iters):
            moved = False
            for j in range(1, len(bps) - 1):
                lo, hi = bps[j - 1] + 2, bps[j + 1] - 2
                if lo > hi:
                    continue
                cur = cost(bps[j - 1], bps[j], types[j - 1]) + cost(bps[j], bps[j + 1], types[j])
                best_i, best_c = bps[j], cur
                for i in range(max(lo, bps[j] - radius), min(hi, bps[j] + radius) + 1):
                    if i == bps[j]:
                        continue
                    c = cost(bps[j - 1], i, types[j - 1]) + cost(i, bps[j + 1], types[j])
                    if c < best_c - 1e-9:
                        best_i, best_c = i, c
                if best_i != bps[j]:
                    bps[j] = best_i
                    moved = True
            if not moved:
                break
        return bps

    def fit_stroke(self, P, cuts, merge=True, relax_r=8):
        """The full cycle for one stroke: hierarchical split -> merge -> boundary relaxation -> model choice
        and merge again. Returns a list of (model, points)."""
        idx = [0] + list(cuts) + [len(P) - 1]
        pieces = []
        for i0, i1 in zip(idx[:-1], idx[1:]):
            if i1 - i0 >= 1:
                pieces += self.fit(P[i0:i1 + 1])
        if merge:
            pieces = self.merge(pieces)
        if relax_r and len(pieces) > 1:
            bps = [0]
            for m, Q in pieces:
                bps.append(bps[-1] + len(Q) - 1)
            types = [m["type"] for m, _ in pieces]
            bps = self.relax(P, bps, types, relax_r)
            pieces = []
            for (i0, i1), t in zip(zip(bps[:-1], bps[1:]), types):
                Q = P[i0:i1 + 1]
                m = self.best(Q) or self.fit_type(Q, t) or self._fallback(Q)
                pieces.append((m, Q))
            if merge:
                pieces = self.merge(pieces)
        return pieces

    def merge(self, pieces):
        """Greedy merge of neighbouring pieces when one model, not more complex than the more complex of the two, fits both."""
        rank = {"L": 0, "A": 1, "C": 2}
        changed = True
        while changed and len(pieces) > 1:
            changed = False
            out = [pieces[0]]
            for m, P in pieces[1:]:
                m0, P0 = out[-1]
                U = np.concatenate([P0, P[1:]])
                hi = max(rank[m0["type"]], rank[m["type"]])
                allow = [t for t, r in rank.items() if r <= hi]
                mu = self.best(U, allow)
                if mu is not None and (self.select == "simplest" or
                                       bic(mu, self.sigma2) <= (bic(m0, self.sigma2) + bic(m, self.sigma2)
                                                                + 2 * math.log(max(len(U), 2)))):
                    out[-1] = (mu, U)
                    changed = True
                else:
                    out.append((m, P))
            pieces = out
        return pieces
