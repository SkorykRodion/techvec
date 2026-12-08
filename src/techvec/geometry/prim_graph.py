"""
Primitives with shared end points: the representation that level 2 (geometry.energy) optimises.

    g = PrimGraph.from_pieces(pieces)        # level-1 result (geometry.fit format) -> graph
    g.to_pieces()                            # back: one list per chain of valence-2 nodes

Nodes are 2D points; a primitive references its two end nodes, so primitives that meet at a junction share
the node and stay connected whatever the optimiser does with it. Parameters besides the end points:

    L  line                  -
    A  circular arc          [phi]                 signed turning angle a -> b (|phi| < 2 pi); phi -> 0 is the line
    C  cubic Bezier          [h1x, h1y, h2x, h2y]  handles relative to a and to b (moving a node keeps the tangent)
    O  full circle           [cx, cy, r]           no nodes

T junctions: a node may be attached to a point of another primitive (attach[node] = (prim, t)); its position is
then that point, so a line ending on a through line stays connected without splitting the through line (one
LINE in CAD, as drawn).

Points on a primitive at parameter t in [0, 1] (point_np / point_torch) are the same formulas in NumPy and torch;
the arc is a + (b - a) * g(t) in complex numbers, g(t) = (e^{i phi t} - 1) / (e^{i phi} - 1), written with sinc so
that it is smooth through phi = 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

N_PARAMS = {"L": 0, "A": 1, "C": 4, "O": 3}
_SAMPLES: dict = {}                    # PrimGraph.prim_samples cache: geometry -> (points, t, min, max)
MAX_PHI = 2 * math.pi - 0.2


@dataclass
class Prim:
    kind: str
    a: int = -1
    b: int = -1
    p: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def copy(self):
        return Prim(self.kind, self.a, self.b, self.p.copy())


# ---------------------------------------------------------------------------- points on a primitive

def _sinc(x):
    return np.sinc(x / np.pi)


def arc_g_np(phi, t):
    """(e^{i phi t} - 1) / (e^{i phi} - 1) as (re, im) arrays."""
    s = t * _sinc(phi * t / 2) / _sinc(phi / 2)
    ang = phi * (t - 1) / 2
    return s * np.cos(ang), s * np.sin(ang)


def point_np(kind, a, b, p, t):
    t = np.asarray(t, float)
    if kind == "L":
        return a + t[:, None] * (b - a)
    if kind == "A":
        gr, gi = arc_g_np(p[0], t)
        d = b - a
        return a + np.stack([d[0] * gr - d[1] * gi, d[0] * gi + d[1] * gr], 1)
    if kind == "C":
        c1, c2 = a + p[:2], b + p[2:]
        mt = 1 - t[:, None]
        tt = t[:, None]
        return mt ** 3 * a + 3 * mt ** 2 * tt * c1 + 3 * mt * tt ** 2 * c2 + tt ** 3 * b
    ang = 2 * np.pi * t
    return np.stack([p[0] + p[2] * np.cos(ang), p[1] + p[2] * np.sin(ang)], 1)


def point_torch(kind, a, b, p, t):
    """Same as point_np; a, b: (m, 2) or (2,), p: (m, k) or (k,), t: (m,)."""
    import torch
    if kind == "L":
        return a + t[:, None] * (b - a)
    if kind == "A":
        phi = p[..., 0]
        s = t * torch.sinc(phi * t / (2 * np.pi)) / torch.sinc(phi / (2 * np.pi))
        ang = phi * (t - 1) / 2
        gr, gi = s * torch.cos(ang), s * torch.sin(ang)
        d = b - a
        return a + torch.stack([d[..., 0] * gr - d[..., 1] * gi, d[..., 0] * gi + d[..., 1] * gr], -1)
    if kind == "C":
        c1, c2 = a + p[..., :2], b + p[..., 2:]
        mt = (1 - t)[:, None]
        tt = t[:, None]
        return mt ** 3 * a + 3 * mt ** 2 * tt * c1 + 3 * mt * tt ** 2 * c2 + tt ** 3 * b
    ang = 2 * np.pi * t
    return torch.stack([p[..., 0] + p[..., 2] * torch.cos(ang), p[..., 1] + p[..., 2] * torch.sin(ang)], -1)


def approx_len(kind, a, b, p):
    if kind == "L":
        return float(np.linalg.norm(b - a))
    if kind == "A":
        ch = float(np.linalg.norm(b - a))
        return ch / max(_sinc(p[0] / 2), 1e-3)
    if kind == "C":
        c = np.array([a, a + p[:2], b + p[2:], b])
        return float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())
    return 2 * math.pi * abs(p[2])


# ---------------------------------------------------------------------------- conversion from / to level 1

def arc_phi(m, a, b):
    """Level-1 arc model (c, r, a0, span) -> phi of the same arc between the given end points."""
    return float(np.clip(m["span"], -MAX_PHI, MAX_PHI))


def level1_model(kind, a, b, p):
    """Prim parameters -> model dict of geometry.primitives (for io.svg / io.dxf)."""
    if kind == "L":
        return {"type": "L"}
    if kind == "A":
        phi = float(p[0])
        if abs(phi) < 1e-4:
            return {"type": "L"}
        e = complex(math.cos(phi) - 1, math.sin(phi))
        z = complex(b[0] - a[0], b[1] - a[1]) / e           # r e^{i a0}
        c = np.array([a[0] - z.real, a[1] - z.imag])
        return {"type": "A", "c": c, "r": abs(z), "a0": math.atan2(z.imag, z.real), "span": phi}
    return {"type": "C", "ctrl": np.array([a, a + p[:2], b + p[2:], b])}


class PrimGraph:
    def __init__(self, nodes=None, prims=None, attach=None):
        self.nodes = np.zeros((0, 2)) if nodes is None else np.asarray(nodes, float)
        self.prims: list[Prim] = prims or []
        self.attach: dict[int, tuple[int, float]] = dict(attach or {})

    def copy(self):
        return PrimGraph(self.nodes.copy(), [q.copy() for q in self.prims], self.attach)

    def point(self, k, t):
        q = self.prims[k]
        A, B = (self.nodes[q.a], self.nodes[q.b]) if q.kind != "O" else (None, None)
        return point_np(q.kind, A, B, q.p, np.array([t]))[0]

    def can_attach(self, n, k):
        """Node n may sit on primitive k: k does not use n, and k's ends do not (transitively) sit on n's primitives."""
        q = self.prims[k]
        if q.kind != "O" and n in (q.a, q.b):
            return False
        seen, todo = set(), [k]
        while todo:
            h = todo.pop()
            if h in seen:
                continue
            seen.add(h)
            qh = self.prims[h]
            if qh.kind == "O":
                continue
            for e in (qh.a, qh.b):
                if e == n:
                    return False
                if e in self.attach:
                    todo.append(self.attach[e][0])
        return True

    def sync(self):
        """Attached nodes -> their points on the host primitives (hosts may themselves end on attached nodes)."""
        for _ in range(3):
            for n, (k, t) in self.attach.items():
                self.nodes[n] = self.point(k, t)
        return self

    def remove_prims(self, ks):
        """Copy without primitives ks; nodes attached to them become free."""
        ks = set(ks)
        new_id = {}
        prims = []
        for k, q in enumerate(self.prims):
            if k not in ks:
                new_id[k] = len(prims)
                prims.append(q.copy())
        att = {n: (new_id[k], t) for n, (k, t) in self.attach.items() if k in new_id}
        return PrimGraph(self.nodes.copy(), prims, att)

    def reattach(self, nodes, hosts):
        """Nodes that were attached to replaced primitives -> nearest point of the new primitives `hosts`."""
        for n in nodes:
            d, kk, tt = self.project(self.nodes[n][None], idx=[h for h in hosts if self.can_attach(n, h)])
            if np.isfinite(d[0]) and kk[0] >= 0:
                self.attach[n] = (int(kk[0]), float(tt[0]))
            else:
                self.attach.pop(n, None)

    # -------------------------------------------------------------- building

    def add_node(self, xy):
        self.nodes = np.vstack([self.nodes, np.asarray(xy, float)[None]])
        return len(self.nodes) - 1

    def ends(self, q: Prim):
        return self.nodes[q.a], self.nodes[q.b]

    @classmethod
    def from_pieces(cls, all_pieces, eps=1e-3):
        """geometry.fit result -> graph; end points closer than eps become one node."""
        from techvec.geometry.fit import is_circle
        g = cls()
        pts, prims_raw = [], []
        for pieces in all_pieces:
            if is_circle(pieces):
                m = pieces[0][1]
                g.prims.append(Prim("O", p=np.array([m["c"][0], m["c"][1], m["r"]], float)))
                continue
            for m, P in pieces:
                prims_raw.append((m, len(pts), len(pts) + 1))
                pts += [P[0], P[-1]]
        if not pts:
            return g
        pts = np.array(pts, float)
        node = cluster(pts, eps)
        g.nodes = np.zeros((node.max() + 1, 2))
        np.add.at(g.nodes, node, pts)
        g.nodes /= np.bincount(node)[:, None]
        for m, i, j in prims_raw:
            a, b = node[i], node[j]
            if a == b and m["type"] != "A" and m["type"] != "C":
                continue
            A, B = g.nodes[a], g.nodes[b]
            if m["type"] == "L":
                g.prims.append(Prim("L", a, b))
            elif m["type"] == "A":
                g.prims.append(Prim("A", a, b, np.array([arc_phi(m, A, B)])))
            else:
                c = m["ctrl"]
                g.prims.append(Prim("C", a, b, np.concatenate([c[1] - A, c[2] - B])))
        return g

    def degree(self):
        deg = np.zeros(len(self.nodes), int)
        for q in self.prims:
            if q.kind != "O":
                deg[q.a] += 1
                deg[q.b] += 1
        return deg

    def compact(self):
        """Drop nodes no primitive uses, renumber."""
        used = sorted({i for q in self.prims if q.kind != "O" for i in (q.a, q.b)})
        remap = {o: n for n, o in enumerate(used)}
        self.nodes = self.nodes[used] if used else np.zeros((0, 2))
        for q in self.prims:
            if q.kind != "O":
                q.a, q.b = remap[q.a], remap[q.b]
        self.attach = {remap[n]: v for n, v in self.attach.items() if n in remap and v[0] < len(self.prims)}
        return self

    def to_pieces(self):
        """Graph -> geometry.fit format: chains through valence-2 nodes become one stroke (one SVG path)."""
        out = []
        deg = self.degree()
        adj = [[] for _ in self.nodes]
        for k, q in enumerate(self.prims):
            if q.kind == "O":
                out.append([("circle", {"type": "O", "c": q.p[:2].copy(), "r": float(q.p[2])})])
            else:
                adj[q.a].append(k)
                adj[q.b].append(k)
        used = np.zeros(len(self.prims), bool)

        def piece(k, start):
            q = self.prims[k]
            fwd = q.a == start
            a, b, p = (q.a, q.b, q.p) if fwd else (q.b, q.a, reverse_params(q))
            A, B = self.nodes[a], self.nodes[b]
            return (level1_model(q.kind, A, B, p), np.array([A, B])), b

        def walk(start, k):
            chain = []
            cur = start
            while True:
                used[k] = True
                pc, cur = piece(k, cur)
                chain.append(pc)
                if deg[cur] != 2 or cur == start:
                    return chain
                nxt = [e for e in adj[cur] if not used[e]]
                if not nxt:
                    return chain
                k = nxt[0]

        for n in range(len(self.nodes)):
            if deg[n] != 2:
                for k in adj[n]:
                    if not used[k]:
                        out.append(walk(n, k))
        for k, q in enumerate(self.prims):
            if not used[k] and q.kind != "O":
                out.append(walk(q.a, k))
        return out

    # -------------------------------------------------------------- sampling and projection

    def prim_samples(self, k, spacing=0.5):
        """(points, t) of primitive k, cached by its geometry: moves copy graphs and change a few primitives, the
        rest is sampled again and again otherwise."""
        q = self.prims[k]
        a, b = (self.nodes[q.a], self.nodes[q.b]) if q.kind != "O" else (None, None)
        key = (q.kind, spacing, q.p.tobytes(), None if a is None else a.tobytes() + b.tobytes())
        hit = _SAMPLES.get(key)
        if hit is None:
            n = max(3, int(math.ceil(approx_len(q.kind, a, b, q.p) / spacing)) + 1)
            t = np.linspace(0, 1, n)
            P = point_np(q.kind, a, b, q.p, t)
            hit = (P, t, P.min(0), P.max(0))
            if len(_SAMPLES) > 200_000:
                _SAMPLES.clear()
            _SAMPLES[key] = hit
        return hit

    def samples(self, spacing=0.5, idx=None):
        """Dense points on the primitives: (S (n, 2), prim id (n,), t (n,))."""
        S, K, T = [], [], []
        for k in (range(len(self.prims)) if idx is None else idx):
            P, t, _, _ = self.prim_samples(k, spacing)
            S.append(P)
            K.append(np.full(len(t), k))
            T.append(t)
        if not S:
            return np.zeros((0, 2)), np.zeros(0, int), np.zeros(0)
        return np.concatenate(S), np.concatenate(K), np.concatenate(T)

    def project_on(self, k, x, spacing=0.5):
        """Parameter t of the point of primitive k nearest to x (one point, one primitive: no tree needed)."""
        P, t, _, _ = self.prim_samples(k, spacing)
        j = int(np.argmin(((P - x) ** 2).sum(1)))
        best_t, best_d = t[j], np.inf
        for j0 in (j - 1, j):
            if 0 <= j0 and j0 + 1 < len(P):
                a, ab = P[j0], P[j0 + 1] - P[j0]
                u = float(np.clip((x - a) @ ab / max(ab @ ab, 1e-12), 0, 1))
                d = float(np.linalg.norm(x - a - u * ab))
                if d < best_d:
                    best_d, best_t = d, t[j0] + u * (t[j0 + 1] - t[j0])
        return float(best_t)

    def near(self, lo, hi, margin, idx=None, spacing=0.5):
        """Primitives (of idx) whose samples' bounding box, grown by margin, overlaps the box lo..hi."""
        out = []
        for k in (range(len(self.prims)) if idx is None else idx):
            _, _, pmin, pmax = self.prim_samples(k, spacing)
            if (pmin <= hi + margin).all() and (pmax >= lo - margin).all():
                out.append(k)
        return out

    def project(self, X, max_dist=np.inf, spacing=0.5, idx=None):
        """Nearest primitive point for every X: (distance, prim id, t); distance inf (and id -1) beyond max_dist.

        Nearest dense sample, then the exact projection onto the two sample segments around it. With a finite
        max_dist only primitives that can be that close to the query points are sampled (same result)."""
        if np.isfinite(max_dist) and len(X):
            idx = self.near(X.min(0), X.max(0), max_dist + spacing, idx, spacing)
        S, K, T = self.samples(spacing, idx)
        d = np.full(len(X), np.inf)
        kk = np.full(len(X), -1)
        tt = np.zeros(len(X))
        if not len(S) or not len(X):
            return d, kk, tt
        # several nearest samples: at a shared node the nearest one may belong to the wrong primitive
        _, J = cKDTree(S).query(X, k=min(4, len(S)), distance_upper_bound=max_dist + spacing)
        J = J.reshape(len(X), -1)
        ok = J[:, 0] < len(S)
        if not ok.any():
            return d, kk, tt
        Xo = X[ok]
        n = len(S)
        # all candidate segments at once, in the order (neighbour 1: before, after; neighbour 2: ...) so that argmin
        # picks the same one as a loop with strict "<" would
        Jo = J[ok]
        base = np.repeat(Jo, 2, axis=1)
        hit = base < n
        base = np.where(hit, base, 0)
        J0 = base - np.tile([1, 0], Jo.shape[1])
        J1 = J0 + 1
        J0c, J1c = np.clip(J0, 0, n - 1), np.clip(J1, 0, n - 1)
        valid = (J0 >= 0) & (J1 < n) & (K[J0c] == K[J1c])
        A, B = S[J0c], S[J1c]                                         # (m, 2k, 2)
        AB = B - A
        L2 = np.maximum((AB * AB).sum(-1), 1e-12)
        D = Xo[:, None, :] - A
        sv = np.clip((D * AB).sum(-1) / L2, 0, 1)
        R = D - sv[..., None] * AB
        dd = np.sqrt((R * R).sum(-1))
        R0 = Xo[:, None, :] - S[base]
        dd = np.where(valid, dd, np.sqrt((R0 * R0).sum(-1)))
        dd[~hit] = np.inf
        tv = np.where(valid, T[J0c] + sv * (T[J1c] - T[J0c]), T[base])
        col = np.argmin(dd, axis=1)
        rows = np.arange(len(Xo))
        best_d, best_t, best_k = dd[rows, col], tv[rows, col], K[base[rows, col]]
        best_k = np.where(np.isfinite(best_d), best_k, -1)
        far = best_d > max_dist
        best_d[far] = np.inf
        best_k[far] = -1
        d[ok], kk[ok], tt[ok] = best_d, best_k, best_t
        return d, kk, tt

    def bbox(self, idx, margin):
        S, _, _ = self.samples(1.0, idx)
        return S.min(0) - margin, S.max(0) + margin

    # -------------------------------------------------------------- local edits

    def split(self, k, t):
        """Split primitive k at parameter t: new node, two primitives of the same kind (same curve)."""
        q = self.prims[k]
        A, B = self.ends(q)
        M = point_np(q.kind, A, B, q.p, np.array([t]))[0]
        n = self.add_node(M)
        if q.kind == "L":
            q1, q2 = Prim("L", q.a, n), Prim("L", n, q.b)
        elif q.kind == "A":
            q1, q2 = Prim("A", q.a, n, q.p * t), Prim("A", n, q.b, q.p * (1 - t))
        else:
            c = np.array([A, A + q.p[:2], B + q.p[2:], B])
            l, r = de_casteljau(c, t)
            q1 = Prim("C", q.a, n, np.concatenate([l[1] - l[0], l[2] - l[3]]))
            q2 = Prim("C", n, q.b, np.concatenate([r[1] - r[0], r[2] - r[3]]))
        self.prims[k] = q1
        self.prims.append(q2)
        k2 = len(self.prims) - 1
        for m, (h, th) in list(self.attach.items()):
            if h == k:
                self.attach[m] = (k, th / t) if th <= t else (k2, (th - t) / (1 - t))
        return n


def reverse_params(q: Prim):
    if q.kind == "A":
        return -q.p
    if q.kind == "C":
        return np.concatenate([q.p[2:], q.p[:2]])
    return q.p


def de_casteljau(c, t):
    p01, p12, p23 = c[0] + t * (c[1] - c[0]), c[1] + t * (c[2] - c[1]), c[2] + t * (c[3] - c[2])
    p012, p123 = p01 + t * (p12 - p01), p12 + t * (p23 - p12)
    m = p012 + t * (p123 - p012)
    return np.array([c[0], p01, p012, m]), np.array([m, p123, p23, c[3]])


def cluster(pts, eps):
    """Union-find of points closer than eps -> cluster id per point (0..n-1)."""
    parent = np.arange(len(pts))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in sorted(cKDTree(pts).query_pairs(eps)):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(len(pts))])
    return np.unique(roots, return_inverse=True)[1]


def prim_from_points(kind, P, fitter_fns=None):
    """Fixed-end fit of `kind` to points P (level-1 fitters) -> Prim parameters (nodes not set) or None."""
    from techvec.geometry.primitives import fit_arc, fit_cubic
    a, b = P[0], P[-1]
    if kind == "L":
        return np.zeros(0)
    if kind == "A":
        m = fit_arc(P, a, b, 1.0)
        return None if m is None or abs(m["span"]) > MAX_PHI else np.array([m["span"]])
    m = fit_cubic(P, a, b, 1.0)
    return None if m is None else np.concatenate([m["ctrl"][1] - a, m["ctrl"][2] - b])
