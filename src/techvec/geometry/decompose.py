"""
Level 2 as first described (report, subsection 3.6): primitives straight from the distance field, no polylines.

    g, stats = decompose(field, s, DecomposeConfig())       # -> PrimGraph; then energy.refine(g, ...) as usual

  1. Centre-line points from the field: a node x with small u lies at distance u from the nearest centre line along
     the gradient, so x - u grad(u) / |grad(u)| is a point of that line (nodes with u ~ 0 are on it already).
     The points are averaged in 0.5 px bins.
  2. The canvas is split into 3 x 3 cells recursively down to leaves of `leaf` px. Per leaf: empty (no points),
     one line (all points within tol of their principal axis) or up to `max_lines` lines found one after another
     by RANSAC (junctions and corners inside the leaf). Collinear points with a gap become separate segments.
  3. Bottom-up: inside every 3 x 3 block, two pieces whose ends meet (and no third end there) are replaced by one
     line / arc / cubic through the union of their points if it stays within tol and has a lower BIC
     (the level-1 Fitter); repeated until nothing merges, then one level up. A piece that crosses a block border
     joins its continuation in the block of the next level.
  4. Graph: ends closer than `join` become one node, an end near the inside of another piece is attached to it (T junction),
     a piece closed on itself that is a circle becomes one.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from techvec.config import Config
from techvec.geometry.prim_graph import Prim, PrimGraph, cluster, prim_from_points
from techvec.geometry.primitives import Fitter, bic, fit_circle_free, resample


@dataclass(frozen=True)
class DecomposeConfig(Config):
    tol: float = 1.25          # max deviation, input px
    sigma: float = 0.5         # noise level for BIC, input px
    leaf: float = 5.0          # leaf cell size, input px
    split: int = 3             # children per side
    max_lines: int = 3         # primitives per leaf
    proj: float = 1.5          # field nodes below this distance give centre-line points, input px
    min_pts: int = 3           # fewer points in a leaf (or for a line): empty
    gap: float = 1.5           # gap between collinear points that splits a segment, input px
    join: float = 1.5          # ends this close are one node, input px
    seed: int = 0


def centre_points(u, max_u, bin_size=0.5):
    """Field -> points on centre lines (x, y), averaged in bins of bin_size."""
    gy, gx = np.gradient(u)
    gn = np.hypot(gx, gy)
    ys, xs = np.nonzero(u < max_u)
    uu, gxx, gyy, gnn = u[ys, xs], gx[ys, xs], gy[ys, xs], gn[ys, xs]
    on = uu < 0.5
    ok = on | (gnn > 0.6)
    k = np.where(on, 0.0, uu / np.maximum(gnn, 1e-9))
    P = np.stack([xs - k * gxx, ys - k * gyy], 1)[ok]
    key = np.floor(P / bin_size).astype(np.int64)
    _, inv, cnt = np.unique(key[:, 0] * 1_000_003 + key[:, 1], return_inverse=True, return_counts=True)
    out = np.zeros((len(cnt), 2))
    np.add.at(out, inv.ravel(), P)
    return out / cnt[:, None]


class Piece:
    """Ordered points and their fitted model (geometry.primitives format, ends = first / last point)."""
    __slots__ = ("P", "m")

    def __init__(self, P, m):
        self.P, self.m = P, m


def _line_model(P):
    from techvec.geometry.primitives import fit_line
    return fit_line(P, P[0], P[-1], 1.0)


def _segments_on_line(P, c, e, gap, min_pts):
    """Points near the line (c, e) -> runs without gaps, each ordered along e, ends projected on the line."""
    t = (P - c) @ e
    o = np.argsort(t)
    t, P = t[o], P[o]
    cuts = np.nonzero(np.diff(t) > gap)[0] + 1
    out = []
    for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, len(t)]):
        if hi - lo < min_pts:
            continue
        Q = P[lo:hi].copy()
        Q[0], Q[-1] = c + t[lo] * e, c + t[hi - 1] * e
        out.append(Q)
    return out


def _pca(P):
    c = P.mean(0)
    _, v = np.linalg.eigh(np.cov((P - c).T) if len(P) > 1 else np.eye(2))
    e = v[:, 1]
    return c, e, np.abs((P - c) @ np.array([-e[1], e[0]]))


def fit_leaf(P, tol, cfg_px, rng):
    """Points of one leaf -> list of Pieces (lines)."""
    gap, min_pts, max_lines = cfg_px["gap"], cfg_px["min_pts"], cfg_px["max_lines"]
    if len(P) < min_pts:
        return []
    c, e, r = _pca(P)
    if r.max() <= tol:
        return [Piece(Q, _line_model(Q)) for Q in _segments_on_line(P, c, e, gap, min_pts)]
    out, rest = [], P
    for _ in range(max_lines):
        if len(rest) < min_pts:
            break
        best = None
        n = len(rest)
        for _ in range(min(60, n * (n - 1) // 2)):
            i, j = rng.choice(n, 2, replace=False)
            d = rest[j] - rest[i]
            L = np.hypot(*d)
            if L < 1e-6:
                continue
            nrm = np.array([-d[1], d[0]]) / L
            inl = np.abs((rest - rest[i]) @ nrm) <= tol / 2
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < min_pts:
            break
        c, e, r = _pca(rest[best])
        inl = np.abs((rest - c) @ np.array([-e[1], e[0]])) <= tol / 2
        if inl.sum() < min_pts:
            break
        out += [Piece(Q, _line_model(Q)) for Q in _segments_on_line(rest[inl], c, e, gap, min_pts)]
        rest = rest[~inl]
    return out


def _merge_block(pieces, fitter, join):
    """Greedy end-to-end merging inside one block."""
    changed = True
    while changed and len(pieces) > 1:
        changed = False
        E = np.array([[p.P[0], p.P[-1]] for p in pieces]).reshape(-1, 2)
        tree = cKDTree(E)
        for i in range(len(E)):
            near = [j for j in tree.query_ball_point(E[i], join) if j // 2 != i // 2]
            if len(near) != 1:              # a free end, or a junction (three or more ends)
                continue
            j = near[0]
            if len([k for k in tree.query_ball_point(E[j], join) if k // 2 != j // 2]) != 1:
                continue
            a, b = i // 2, j // 2
            if a == b:
                continue
            Pa = pieces[a].P if i % 2 == 1 else pieces[a].P[::-1]
            Pb = pieces[b].P if j % 2 == 0 else pieces[b].P[::-1]
            U = np.concatenate([Pa, Pb])
            U = resample(U, fitter.step)
            if len(U) < 3:
                continue
            m = fitter.best(U)
            if m is None:
                continue
            ma, mb = pieces[a].m, pieces[b].m
            if bic(m, fitter.sigma2) > bic(ma, fitter.sigma2) + bic(mb, fitter.sigma2) + 2 * math.log(len(U)):
                continue
            new = Piece(U, m)
            pieces = [p for k, p in enumerate(pieces) if k not in (a, b)] + [new]
            changed = True
            break
    return pieces


def _block_of(p, size):
    q = p.P[len(p.P) // 2]
    return int(q[0] // size), int(q[1] // size)


def to_graph(pieces, fitter, join, tol):
    """Pieces -> PrimGraph: ends clustered into nodes, T junctions split, closed circles."""
    g = PrimGraph()
    open_pieces = []
    for p in pieces:
        if np.linalg.norm(p.P[0] - p.P[-1]) <= join and len(p.P) >= 12:
            circ = fit_circle_free(p.P)
            if circ is not None and circ["d"].max() <= tol:
                g.prims.append(Prim("O", p=np.array([circ["c"][0], circ["c"][1], circ["r"]])))
                continue
        open_pieces.append(p)
    if not open_pieces:
        return g
    E = np.array([[p.P[0], p.P[-1]] for p in open_pieces]).reshape(-1, 2)
    node = cluster(E, join)
    g.nodes = np.zeros((node.max() + 1, 2))
    np.add.at(g.nodes, node, E)
    g.nodes /= np.bincount(node)[:, None]
    for k, p in enumerate(open_pieces):
        a, b = node[2 * k], node[2 * k + 1]
        kind = p.m["type"]
        P = p.P.copy()
        P[0], P[-1] = g.nodes[a], g.nodes[b]
        if a == b and kind == "L":
            continue
        prm = prim_from_points(kind, P) if kind != "L" else np.zeros(0)
        if prm is None:
            kind, prm = "L", np.zeros(0)
        g.prims.append(Prim(kind, a, b, prm))
    # T junctions: a node of valence 1 near the inside of another primitive sits on it
    deg = g.degree()
    for n in np.nonzero(deg == 1)[0]:
        own = [k for k, q in enumerate(g.prims) if q.kind != "O" and n in (q.a, q.b)]
        others = [k for k in range(len(g.prims)) if k not in own and g.prims[k].kind != "O"]
        if not others:
            continue
        d, kk, tt = g.project(g.nodes[n][None], join, idx=others)
        if not np.isfinite(d[0]) or tt[0] < 1e-6 or tt[0] > 1 - 1e-6:
            continue
        if g.can_attach(n, int(kk[0])):
            g.attach[int(n)] = (int(kk[0]), float(tt[0]))
    g.sync()
    return g.compact()


def decompose(field, s, cfg: DecomposeConfig):
    """Distance field (energy.DistanceField) -> (PrimGraph, stats); all lengths of cfg in input px, s canvas/px."""
    t0 = time.time()
    tol = cfg.tol * s
    fitter = Fitter(tol=tol, step=s, sigma=cfg.sigma * s, min_len=3 * s)
    C = centre_points(field.u, cfg.proj * s)
    rng = np.random.default_rng(cfg.seed)
    px = {"gap": cfg.gap * s, "min_pts": cfg.min_pts, "max_lines": cfg.max_lines}
    leaf = cfg.leaf * s
    H, W = field.u.shape
    levels = 0
    while leaf * cfg.split ** levels < max(H, W):
        levels += 1
    # leaves
    cell = np.floor(C / leaf).astype(np.int64)
    order = np.lexsort((cell[:, 0], cell[:, 1]))
    C, cell = C[order], cell[order]
    keys = cell[:, 1] * 1_000_003 + cell[:, 0]
    bounds = np.r_[0, np.nonzero(np.diff(keys))[0] + 1, len(keys)]
    pieces = []
    n_leaves = 0
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        n_leaves += 1
        pieces += fit_leaf(C[lo:hi], tol, px, rng)
    join = cfg.join * s
    # a line that only clips a corner of a leaf leaves a stub shorter than the join distance: the gap it leaves
    # is closed by joining anyway, and its two ends would make the neighbours' joint look like a junction
    pieces = [p for p in pieces if np.linalg.norm(p.P[-1] - p.P[0]) > join]
    stats = {"centre_points": len(C), "leaves_with_points": n_leaves, "levels": levels, "leaf_pieces": len(pieces)}
    # bottom-up merging, block by block
    for lev in range(1, levels + 1):
        size = leaf * cfg.split ** lev
        blocks = {}
        for p in pieces:
            blocks.setdefault(_block_of(p, size), []).append(p)
        pieces = []
        for key in sorted(blocks):
            pieces += _merge_block(blocks[key], fitter, join)
        stats[f"pieces_level{lev}"] = len(pieces)
    g = to_graph(pieces, fitter, join, tol)
    stats.update(prims=len(g.prims), seconds=time.time() - t0)
    return g, stats
