"""
Level 2: primitives fitted directly to the predicted distance field by minimising an energy.

    field = DistanceField(vectorization.distance, clip)       # canvas units
    g, stats = refine(PrimGraph.from_pieces(pieces), field, EnergyConfig(), s)

Energy of a primitive graph G (all lengths in canvas pixels):

    E(G) = sum_x w (min(d(x, G), clip) - u(x))^2  +  sum_{q in G} lam (1 + lam_param * k_q)

u is the field predicted by the network, d(x, G) the distance from field node x to the nearest primitive, clip the
field's clipping distance, w = 1 / (2 clip) so that the data term of a line is ~ its length times the mean squared
residual, k_q the number of parameters of q besides its end points. Junctions are nodes shared by primitives, so
connections stay consistent by construction; the minimum over primitives in d is exactly how the field itself
behaves at a junction. Every accepted change also has to keep the tolerance: the field along a primitive is at
most `tol` (it lies on a centre line) and no centre-line pixel that was within `tol` of the drawing loses it.

Optimisation alternates
  - continuous: end points and parameters by L-BFGS (torch), nearest primitive / parameter of every field node
    re-assigned between rounds (the gradient of a distance at a fixed nearest point is exact);
  - discrete moves, each accepted only if it lowers E and keeps the tolerance:
      join     close a gap: a free end moves onto a nearby free end or onto another primitive (T junction)
      add      centre-line pixels farther than tol from everything -> traced, fitted (level-1 fitter), added
      delete   a primitive the field does not support (spur, line between two merged lines)
      collapse a short primitive contracted to one node (a fillet the round field put into a sharp corner)
      merge    two primitives through a valence-2 node -> one line / arc / cubic
      simplify cubic -> arc / line, arc -> line
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from techvec.config import Config
from techvec.geometry.prim_graph import (MAX_PHI, N_PARAMS, Prim, PrimGraph, point_np, point_torch,
                                         prim_from_points, reverse_params)
from techvec.geometry.primitives import Fitter, resample


@dataclass(frozen=True)
class EnergyConfig(Config):
    tol: float = 1.25          # max deviation, px of the input image (as FitConfig.tol)
    lam: float = 4.0           # cost of one primitive, in (input px)^3: length x squared residual
    lam_param: float = 0.25    # extra cost per parameter, fraction of lam
    valley: float = 0.5        # field below this is centre-line evidence, input px
    rounds: int = 4            # continuous optimisation: re-assignment rounds (first global pass)
    pass_rounds: int = 4       # ... global pass after each round of moves (the graph is nearly optimised already)
    move_rounds: int = 2       # ... local, for every candidate move
    screen: float = 1.5        # candidates (merge, simplify) farther than screen x tol off the field are not optimised
    lbfgs_iters: int = 15      # L-BFGS iterations per round
    passes: int = 3            # rounds of discrete moves (stops early when nothing changes)
    join_r: float = 4.0        # max gap a free end may close, input px
    dangle: float = 2.0        # cost of a free end within join_r of other primitives, in units of lam
    min_add: float = 3.0       # min length of an added centre line, input px
    collapse: float = 10.0     # primitives shorter than this may be contracted to a node, input px
    moves: str = "join,add,delete,collapse,merge,simplify"
    merged_field: bool = False # double contours merged at level 1: refine on merged_field instead of the raw field


_KEY = 1 << 32          # cell key = kx * _KEY + ky


class DistanceField:
    """Field values on the grid of the network output; node (i, j) is the canvas point (x = j, y = i).

    X / uX: nodes of the data term (every `stride`-th node of the band around the lines, plus a margin);
    V / uV: all nodes with u < clip / 3 (centre-line evidence, for the coverage checks), at full resolution."""

    def __init__(self, u, clip, margin=4, stride=2):
        self.u = np.asarray(u, float)
        self.clip = float(clip)
        self.stride = stride
        band = self.u < self.clip - 0.25
        dom = ndimage.binary_dilation(band, iterations=margin) if band.any() else band
        sub = np.zeros_like(dom)
        sub[::stride, ::stride] = True
        ys, xs = np.nonzero(dom & sub)
        self.X = np.stack([xs, ys], 1).astype(float)
        self.uX = self.u[ys, xs]
        ys, xs = np.nonzero(self.u < self.clip / 3)
        self.V = np.stack([xs, ys], 1).astype(float)
        self.uV = self.u[ys, xs]
        self.cell = max(self.clip, 4.0)
        self._grids = {}

    def at(self, P):
        return ndimage.map_coordinates(self.u, [P[:, 1], P[:, 0]], order=1, mode="nearest")

    # regions: None (everything) or an array of points (samples of the primitives a change touches); a region
    # selects the nodes within `margin` of those points through a grid of cells (exactly the nodes whose clipped
    # distance to the changed primitives can change, and a few more), which for a long diagonal line is far fewer
    # than its bounding box

    def _grid(self, X):
        cell = self.cell
        kx, ky = np.floor(X[:, 0] / cell).astype(np.int64), np.floor(X[:, 1] / cell).astype(np.int64)
        key = kx * _KEY + ky
        order = np.argsort(key, kind="stable")
        uk, start = np.unique(key[order], return_index=True)
        return order, uk, start, np.r_[start[1:], len(order)]

    def _in(self, which, region, margin):
        if region is None:
            return slice(None)
        if self._grids.get(which) is None:
            self._grids[which] = self._grid(self.X if which == "X" else self.V)
        order, uk, start, end = self._grids[which]
        if not len(uk) or not len(region):
            return np.zeros(0, int)
        r = int(math.ceil(margin / self.cell))
        c = np.unique(np.floor(region / self.cell).astype(np.int64), axis=0)
        off = np.arange(-r, r + 1)
        ox, oy = np.meshgrid(off, off, indexing="ij")
        keys = np.unique(((c[:, 0, None] + ox.ravel()) * _KEY + (c[:, 1, None] + oy.ravel())).ravel())
        pos = np.searchsorted(uk, keys)
        hit = pos < len(uk)
        hit[hit] = uk[pos[hit]] == keys[hit]
        pos = pos[hit]
        if not len(pos):
            return np.zeros(0, int)
        return np.sort(np.concatenate([order[start[i]:end[i]] for i in pos]))

    def data_nodes(self, region=None, margin=None):
        i = self._in("X", region, self.clip + 1 if margin is None else margin)
        return self.X[i], self.uX[i]

    def valley_nodes(self, thr, region=None, margin=None):
        i = self._in("V", region, self.clip + 1 if margin is None else margin)
        V, uV = self.V[i], self.uV[i]
        return V[uV <= thr]


def merged_field(u, clip, removed, strokes, tol):
    """The field after level 1 merged double contours (FitConfig.double): around the removed edges the two valleys
    of a line thicker than the training range give way to the distance to the strokes that are left, so level 2 does
    not put the edges back (move_add). Lines crossing the band keep their valley: they are strokes too; a valley
    explained by neither the edges nor the strokes keeps its values. tol in canvas units. Nothing removed: u."""
    if not len(removed):
        return u
    from scipy.spatial import cKDTree
    u = np.array(u, dtype=float)
    H, W = u.shape
    near = np.ones((H, W), bool)
    ij = np.round(removed).astype(int)
    near[np.clip(ij[:, 1], 0, H - 1), np.clip(ij[:, 0], 0, W - 1)] = False
    ys, xs = np.nonzero(ndimage.distance_transform_edt(near) <= clip + 1)
    X = np.stack([xs, ys], 1).astype(float)
    dr = cKDTree(removed).query(X)[0]
    ds = cKDTree(np.concatenate([resample(p, 0.5) for p in strokes])).query(X)[0]
    # a pixel belongs to the removed edges when they predict its value (within tol) or the strokes do
    val = u[ys, xs]
    mine = (dr < clip) & (np.minimum(dr, ds) <= val + tol)
    u[ys[mine], xs[mine]] = np.minimum(ds[mine], clip)
    return u


class Energy:
    def __init__(self, field: DistanceField, cfg: EnergyConfig, s: float):
        self.f, self.cfg, self.s = field, cfg, s
        self.w = field.stride ** 2 / (2 * field.clip)
        self.lam = cfg.lam * s ** 3
        self.tol = cfg.tol * s
        self.valley = cfg.valley * s

    # -------------------------------------------------------------- terms

    def cost(self, q: Prim):
        return self.lam * (1 + self.cfg.lam_param * N_PARAMS[q.kind])

    def complexity(self, g: PrimGraph):
        """Primitive costs + connection term (free ends that nearly touch other primitives)."""
        return sum(self.cost(q) for q in g.prims) + self.cfg.dangle * self.lam * len(dangling(g, self.cfg.join_r * self.s))

    def data(self, g: PrimGraph, box=None):
        X, u = self.f.data_nodes(box)
        d, _, _ = g.project(X, self.f.clip)
        r = np.minimum(d, self.f.clip) - u
        return self.w * float(r @ r)

    def total(self, g):
        return self.data(g) + self.complexity(g)

    # -------------------------------------------------------------- tolerance

    def on_field(self, g: PrimGraph, idx, slack=1.0):
        """Primitives idx lie on centre lines: the field along them is at most tol (times slack)."""
        if not idx:
            return True
        S, _, _ = g.samples(0.5, idx)
        return bool(self.f.at(S).max() <= self.tol * slack)

    def uncovered(self, g: PrimGraph, box=None):
        """Centre-line field nodes (in box) farther than tol from every primitive."""
        V = self.f.valley_nodes(self.valley, box)
        if not len(V):
            return 0
        d, _, _ = g.project(V, self.tol)
        return int(np.isinf(d).sum())

    # -------------------------------------------------------------- a local change

    def box(self, graphs_idx, margin=None):
        """Region touched by the given (graph, prim ids) pairs: their samples (None if empty)."""
        pts = [g.samples(1.0, idx)[0] for g, idx in graphs_idx if idx]
        pts = [p for p in pts if len(p)]
        return np.concatenate(pts) if pts else None

    def delta(self, g_old, idx_old, g_new, idx_new, check=True):
        """E(new) - E(old) on the affected region; inf if the new graph breaks the tolerance."""
        box = self.box([(g_old, idx_old), (g_new, idx_new)])
        if box is None:
            return self.complexity(g_new) - self.complexity(g_old)
        if check:
            if not self.on_field(g_new, idx_new):
                return math.inf
            if self.uncovered(g_new, box) > self.uncovered(g_old, box):
                return math.inf
        return (self.data(g_new, box) + self.complexity(g_new)) - (self.data(g_old, box) + self.complexity(g_old))


def dangling(g: PrimGraph, r):
    """Free ends (valence 1, not attached) within r of a primitive other than their own: [(node, own prim)]."""
    at = _prims_at(g)
    cand = [(n, at[n][0]) for n in range(len(g.nodes)) if len(at[n]) == 1 and n not in g.attach]
    if not cand:
        return []
    S, K, _ = g.samples(0.5)
    if not len(S):
        return []
    from scipy.spatial import cKDTree
    tree = cKDTree(S)
    out = []
    for n, own in cand:
        near = tree.query_ball_point(g.nodes[n], r)
        if any(K[j] != own for j in near):
            out.append((n, own))
    return out


# ---------------------------------------------------------------------------- continuous optimisation

def optimize(g: PrimGraph, E: Energy, idx=None, fixed_nodes=(), rounds=None, iters=None):
    """L-BFGS over end points and parameters of primitives idx (default all), in place.

    Nodes shared with primitives outside idx, and fixed_nodes, stay where they are."""
    import torch
    cfg = E.cfg
    rounds = cfg.rounds if rounds is None else rounds
    iters = cfg.lbfgs_iters if iters is None else iters
    idx = list(range(len(g.prims))) if idx is None else list(idx)
    if not idx:
        return g
    X_all, u_all = E.f.data_nodes(E.box([(g, idx)]) if len(idx) < len(g.prims) else None)
    opt_set = set(idx)
    # a node moves only if every primitive using it is optimised: the field around the others is not in the loss
    others = {i for k, q in enumerate(g.prims) if k not in opt_set and q.kind != "O" for i in (q.a, q.b)}
    free = sorted({i for k in idx if g.prims[k].kind != "O" for i in (g.prims[k].a, g.prims[k].b)}
                  - set(fixed_nodes) - others)
    if not free and all(g.prims[k].kind == "L" for k in idx):
        return g                            # nothing to move
    dt = torch.float64
    for _ in range(rounds):
        _, kk, tt = g.project(X_all, E.f.clip)
        use = np.isin(kk, idx)
        if not use.any():
            break
        X = torch.tensor(X_all[use], dtype=dt)
        u = torch.tensor(u_all[use], dtype=dt)
        kk, tt = kk[use], torch.tensor(tt[use], dtype=dt)
        base = torch.tensor(g.nodes, dtype=dt)
        delta = torch.zeros((len(free), 2), dtype=dt, requires_grad=True)
        free_t = torch.tensor(free, dtype=torch.long)
        groups, params = {}, [delta]
        for kind in ("L", "A", "C", "O"):
            ks = [k for k in idx if g.prims[k].kind == kind]
            if not ks:
                continue
            row = np.full(len(g.prims), -1)
            row[ks] = np.arange(len(ks))
            pix = np.nonzero(row[kk] >= 0)[0]
            if not len(pix):
                continue
            rows = torch.tensor(row[kk[pix]], dtype=torch.long)
            P = torch.tensor(np.array([g.prims[k].p for k in ks]), dtype=dt).reshape(len(ks), -1)
            P.requires_grad_(kind != "L")
            if kind != "L":
                params.append(P)
            A = torch.tensor([g.prims[k].a for k in ks], dtype=torch.long)
            B = torch.tensor([g.prims[k].b for k in ks], dtype=torch.long)
            groups[kind] = (ks, torch.tensor(pix), rows, P, A, B)
        clip = E.f.clip

        # called only by opt.step below, within this round: the loop variables it reads are this round's
        def closure():
            opt.zero_grad()
            nodes = base.index_add(0, free_t, delta) if len(free) else base
            loss = 0.0
            for kind, (ks, pix, rows, P, A, B) in groups.items():
                p = P[rows]
                if kind == "A":
                    p = p.clamp(-MAX_PHI, MAX_PHI)
                S = point_torch(kind, nodes[A[rows]] if kind != "O" else None,
                                nodes[B[rows]] if kind != "O" else None, p, tt[pix])
                dd = torch.sqrt(((X[pix] - S) ** 2).sum(-1) + 1e-12).clamp(max=clip)
                r = dd - u[pix]
                loss = loss + E.w * (r * r).sum()
            if not torch.is_tensor(loss) or not loss.requires_grad:
                return torch.zeros((), dtype=dt) + float(loss)
            loss.backward()
            return loss

        opt = torch.optim.LBFGS(params, lr=1, max_iter=iters, line_search_fn="strong_wolfe")
        opt.step(closure)
        with torch.no_grad():
            if len(free):
                g.nodes[free] = (base[free_t] + delta).numpy()
            for kind, (ks, _, _, P, _, _) in groups.items():
                if kind == "L":
                    continue
                Pn = P.detach().numpy()
                for r, k in enumerate(ks):
                    g.prims[k].p = Pn[r].copy()
                    if kind == "A":
                        g.prims[k].p[0] = float(np.clip(g.prims[k].p[0], -MAX_PHI, MAX_PHI))
        # attached nodes moved freely in this round: back onto their hosts (the parameter t slides)
        for n, (h, _) in list(g.attach.items()):
            g.attach[n] = (h, g.project_on(h, g.nodes[n]))
        g.sync()
    return g


# ---------------------------------------------------------------------------- discrete moves

def _prims_at(g):
    at = [[] for _ in g.nodes]
    for k, q in enumerate(g.prims):
        if q.kind != "O":
            at[q.a].append(k)
            at[q.b].append(k)
    return at


def _end_at(g, k, t, eps):
    """End node of primitive k if its point at t is within eps of it (or t is 0 / 1), else None."""
    q = g.prims[k]
    M = point_np(q.kind, *g.ends(q), q.p, np.array([t]))[0]
    for end, tv in ((q.a, 0.0), (q.b, 1.0)):
        if abs(t - tv) < 1e-9 or np.linalg.norm(g.nodes[end] - M) < eps:
            return end
    return None


def _drop_degenerate(g):
    """Without lines whose two ends are one node (attachments renumbered with the primitives)."""
    bad = [k for k, q in enumerate(g.prims) if q.kind == "L" and q.a == q.b]
    return g.remove_prims(bad) if bad else g


def move_join(g, E, stats):
    """Free ends near other primitives: onto a nearby end (one node) or onto the primitive (T junction)."""
    r = E.cfg.join_r * E.s
    failed = set()
    changed = True
    while changed:
        changed = False
        for n, own in dangling(g, r):
            key = _key(g, n, g.prims[own].a, g.prims[own].b)
            if key in failed:
                continue
            failed.add(key)
            others = [k for k in range(len(g.prims)) if k != own and g.prims[k].kind != "O"]
            d, kk, tt = g.project(g.nodes[n][None], r, idx=others)
            if not np.isfinite(d[0]):
                continue
            k, t = int(kk[0]), float(tt[0])
            g2 = g.copy()
            tgt = _end_at(g, k, t, 0.5 * E.s)
            if tgt is not None and tgt != n:
                q = g2.prims[own]
                q.a, q.b = (tgt if q.a == n else q.a), (tgt if q.b == n else q.b)
                if q.a == q.b and q.kind == "L":
                    continue
            elif g2.can_attach(n, k):
                g2.attach[n] = (k, t)
                g2.sync()
            else:
                continue
            optimize(g2, E, [own], rounds=E.cfg.move_rounds, iters=10)
            dE = E.delta(g, [own, k], g2, [own, k])
            if dE < 0:
                g = g2.compact()
                stats["join"] += 1
                changed = True
                break
    return g


def _trace(mask):
    """Pixels of one component -> the longest path through its skeleton, as (n, 2) points (x, y)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order
    from skimage.morphology import skeletonize
    sk = skeletonize(mask)
    ys, xs = np.nonzero(sk)
    if len(xs) < 2:
        return None
    id_of = -np.ones(mask.shape, int)
    id_of[ys, xs] = np.arange(len(xs))
    rows, cols = [], []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == dx == 0:
                continue
            y2, x2 = ys + dy, xs + dx
            ok = (y2 >= 0) & (y2 < mask.shape[0]) & (x2 >= 0) & (x2 < mask.shape[1])
            j = np.full(len(xs), -1)
            j[ok] = id_of[y2[ok], x2[ok]]
            m = j >= 0
            rows += list(np.nonzero(m)[0])
            cols += list(j[m])
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(xs), len(xs))).tocsr()
    # diameter of the skeleton tree: farthest from any node, then farthest from that (BFS hops)
    def farthest(src):
        order, pred = breadth_first_order(A, src, directed=False, return_predecessors=True)
        return order[-1], pred
    a, _ = farthest(0)
    b, pred = farthest(a)
    path = [b]
    while path[-1] != a and pred[path[-1]] >= 0:
        path.append(pred[path[-1]])
    return np.stack([xs[path], ys[path]], 1).astype(float)


def move_add(g, E, stats):
    """Centre lines the graph does not cover -> traced, fitted, connected to what is near, added."""
    f = E.f
    V = f.valley_nodes(E.valley)
    if not len(V):
        return g
    d, _, _ = g.project(V, E.tol)
    miss = V[np.isinf(d)].astype(int)
    if not len(miss):
        return g
    mask = np.zeros(f.u.shape, bool)
    mask[miss[:, 1], miss[:, 0]] = True
    lab, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    fitter = Fitter(tol=E.tol, step=E.s, sigma=0.5 * E.s, min_len=3 * E.s)
    snap = E.cfg.join_r * E.s
    for c, sl in enumerate(ndimage.find_objects(lab), 1):
        comp = lab[sl] == c
        if comp.sum() < E.cfg.min_add * E.s:
            continue
        path = _trace(comp)
        if path is None:
            continue
        path += [sl[1].start, sl[0].start]
        P = resample(path, E.s)
        if len(P) < 2 or np.linalg.norm(P[-1] - P[0]) < E.cfg.min_add * E.s and len(P) < E.cfg.min_add * 2:
            continue
        pieces = fitter.fit(P)
        g2 = g.copy()
        nodes = [Q[0] for _, Q in pieces] + [pieces[-1][1][-1]]
        ids = [g2.add_node(p) for p in nodes]
        new = []
        for i, (m, Q) in enumerate(pieces):
            kind = m["type"]
            p = prim_from_points(kind, Q) if kind != "L" else np.zeros(0)
            if p is None:
                kind, p = "L", np.zeros(0)
            g2.prims.append(Prim(kind, ids[i], ids[i + 1], p))
            new.append(len(g2.prims) - 1)
        # connect the two ends to nearby nodes / primitives
        n_old = len(g.prims)
        touched = list(new)
        for end in (ids[0], ids[-1]):
            dd, kk, tt = g2.project(g2.nodes[end][None], snap, idx=list(range(n_old)))
            if not np.isfinite(dd[0]):
                continue
            k, t = int(kk[0]), float(tt[0])
            q = g2.prims[k]
            if q.kind == "O":
                continue
            tgt = _end_at(g2, k, t, dd[0] + 0.5 * E.s)
            if tgt is None:
                if g2.can_attach(end, k):
                    g2.attach[end] = (k, t)
                    g2.sync()
                continue
            for kn in new:
                qn = g2.prims[kn]
                if qn.a == end:
                    qn.a = tgt
                if qn.b == end:
                    qn.b = tgt
        n_before = len(g2.prims)
        g2 = _drop_degenerate(g2)
        if len(g2.prims) != n_before:
            continue                                  # an end snapped onto its own other end: not a line to add
        touched = [k for k in touched if k < len(g2.prims)]
        optimize(g2, E, touched, rounds=E.cfg.move_rounds, iters=10)
        dE = E.delta(g, [], g2, touched, check=False)
        if dE < 0 and E.on_field(g2, touched):
            g = g2.compact()
            stats["add"] += 1
    return g


def move_delete(g, E, stats):
    k = 0
    while k < len(g.prims):
        g2 = g.remove_prims([k])
        if E.delta(g, [k], g2, []) < 0:
            g = g2.compact()
            stats["delete"] += 1
        else:
            k += 1
    return g


def _oriented_points(g, k, start, spacing):
    q = g.prims[k]
    a, b, p = (q.a, q.b, q.p) if q.a == start else (q.b, q.a, reverse_params(q))
    A, B = g.nodes[a], g.nodes[b]
    L = max(2, int(np.linalg.norm(B - A) / spacing) + 2)
    n = max(L, 16)
    return point_np(q.kind, A, B, p, np.linspace(0, 1, n)), b


def _replace_options(P, kinds, tol=None):
    """Fixed-end fits of each kind to points P; with tol, only those within tol of P (cheap pre-check before
    the field is consulted: a union that misses its own points by more than tol cannot pass on_field either)."""
    from techvec.geometry.primitives import fit_arc, fit_cubic, fit_line
    fits = {"L": fit_line, "A": fit_arc, "C": fit_cubic}
    for kind in kinds:
        if tol is not None:
            m = fits[kind](P, P[0], P[-1], 1.0)
            if m is None or m["d"].max() > tol or m["back"] > 1.5 * tol:
                continue
        p = prim_from_points(kind, P)
        if p is not None:
            yield kind, p


def _key(g, *nodes):
    return tuple(round(float(v), 2) for n in nodes for v in g.nodes[n])


def move_merge(g, E, stats):
    """Two primitives meeting at a node -> one primitive. At a junction (valence >= 3) the others then sit on it."""
    failed = set()
    changed = True
    while changed:
        changed = False
        at = _prims_at(g)
        for n in range(len(g.nodes)):
            if len(at[n]) < 2 or n in g.attach:
                continue
            for i1 in range(len(at[n])):
                for i2 in range(i1 + 1, len(at[n])):
                    k1, k2 = at[n][i1], at[n][i2]
                    key = (_key(g, n, g.prims[k1].a, g.prims[k1].b, g.prims[k2].a, g.prims[k2].b),
                           g.prims[k1].kind, g.prims[k2].kind)
                    if key in failed:
                        continue
                    g2 = _merge_pair(g, E, n, k1, k2, [k for k in at[n] if k not in (k1, k2)])
                    if g2 is None:
                        failed.add(key)
                        continue
                    g = g2.compact()
                    stats["merge"] += 1
                    changed = True
                    break
                if changed:
                    break
            if changed:
                break
    return g


def _merge_pair(g, E, n, k1, k2, rest):
    if k1 == k2:
        return None
    q1, q2 = g.prims[k1], g.prims[k2]
    x = q1.b if q1.a == n else q1.a
    y = q2.b if q2.a == n else q2.a
    if x == y or x == n or y == n:
        return None
    hosted = [m for m, (h, _) in g.attach.items() if h in (k1, k2)]
    P1, _ = _oriented_points(g, k1, x, E.s)
    P2, _ = _oriented_points(g, k2, n, E.s)
    P = resample(np.concatenate([P1, P2[1:]]), E.s)
    best, best_g = 0.0, None
    for kind, p in _replace_options(P, ("L", "A", "C"), E.tol):
        g2 = g.remove_prims([k1, k2])
        g2.prims.append(Prim(kind, x, y, p))
        kn = len(g2.prims) - 1
        g2.reattach(hosted + ([n] if rest else []), [kn])
        if rest and n not in g2.attach:
            continue
        g2.sync()
        # screening: a candidate far off the field before optimisation practically never ends within tol after
        # it (measured: 1 of 54), and the local optimisation is the expensive part of a move
        if not E.on_field(g2, [kn], E.cfg.screen):
            continue
        optimize(g2, E, [kn], fixed_nodes=(x, y), rounds=E.cfg.move_rounds, iters=10)
        dE = E.delta(g, [k1, k2] + rest, g2, [kn] + [k - (k > k1) - (k > k2) for k in rest])
        if dE < best:
            best, best_g = dE, g2
    return best_g


def move_collapse(g, E, stats):
    from techvec.geometry.prim_graph import approx_len
    lim = E.cfg.collapse * E.s
    k = 0
    while k < len(g.prims):
        q = g.prims[k]
        if q.kind == "O" or q.a == q.b or approx_len(q.kind, *g.ends(q), q.p) > lim \
                or q.a in g.attach or q.b in g.attach:
            k += 1
            continue
        a, b = q.a, q.b
        g2 = g.remove_prims([k])
        g2.nodes[a] = 0.5 * (g2.nodes[a] + g2.nodes[b])
        for r in g2.prims:
            if r.kind != "O":
                r.a, r.b = (a if r.a == b else r.a), (a if r.b == b else r.b)
        g2 = _drop_degenerate(g2)
        hosted = [m for m, (h, _) in g.attach.items() if h == k]
        touched = [i for i, r in enumerate(g2.prims) if r.kind != "O" and a in (r.a, r.b)]
        g2.reattach(hosted, touched)
        g2.sync()
        optimize(g2, E, touched, rounds=E.cfg.move_rounds, iters=10)
        old = [i for i, r in enumerate(g.prims) if r.kind != "O" and (a in (r.a, r.b) or b in (r.a, r.b))]
        if touched and E.delta(g, old, g2, touched) < 0:
            g = g2.compact()
            stats["collapse"] += 1
        else:
            k += 1
    return g


def move_simplify(g, E, stats):
    simpler = {"C": ("L", "A"), "A": ("L",)}
    for k in range(len(g.prims)):
        q = g.prims[k]
        if q.kind not in simpler:
            continue
        P, _ = _oriented_points(g, k, q.a, E.s)
        best, best_g = 0.0, None
        for kind, p in _replace_options(P, simpler[q.kind], E.tol):
            g2 = g.copy()
            g2.prims[k] = Prim(kind, q.a, q.b, p)
            if not E.on_field(g2, [k], E.cfg.screen):
                continue
            optimize(g2, E, [k], rounds=E.cfg.move_rounds, iters=10)
            dE = E.delta(g, [k], g2, [k])
            if dE < best:
                best, best_g = dE, g2
        if best_g is not None:
            g = best_g
            stats["simplify"] += 1
    return g


MOVES = {"join": move_join, "add": move_add, "delete": move_delete, "collapse": move_collapse, "merge": move_merge,
         "simplify": move_simplify}


def refine(g: PrimGraph, field: DistanceField, cfg: EnergyConfig, s: float):
    """Minimise E from the initial graph g. Returns (graph, stats)."""
    E = Energy(field, cfg, s)
    t0 = time.time()
    g = g.copy().compact()
    stats = {"E0": E.total(g), "prims0": len(g.prims), **{m: 0 for m in MOVES}}
    optimize(g, E)
    moves = [m.strip() for m in cfg.moves.split(",") if m.strip()]
    for _ in range(cfg.passes):
        before = sum(stats[m] for m in MOVES)
        for m in moves:
            g = MOVES[m](g, E, stats)
        optimize(g, E, rounds=cfg.pass_rounds)
        if sum(stats[m] for m in MOVES) == before:
            break
    stats.update(E=E.total(g), prims=len(g.prims), attached=len(g.attach),
                 dangling=len(dangling(g, cfg.join_r * s)), seconds=time.time() - t0)
    return g, stats
