"""Polylines -> strokes: endpoint merging, double contours, corners, H/V snapping."""
from __future__ import annotations

from scipy import ndimage
from scipy.spatial import cKDTree
import math
import numpy as np

from techvec.geometry.primitives import fit_arc
from techvec.geometry.primitives import fit_cubic
from techvec.geometry.primitives import fit_line
from techvec.geometry.primitives import poly_len
from techvec.geometry.primitives import resample


def find_corners(P, w, ang_deg, ratio):
    """Corner indices of a uniformly resampled polyline P: a peak of the turn over a window of ±w."""
    n = len(P)
    if n < 2 * w + 3:
        return []
    u = P[w:] - P[:-w]                       # direction over a window of length w
    th = np.arctan2(u[:, 1], u[:, 0])
    # turn at point i: between the windows [i-w, i] and [i, i+w]
    turn = np.zeros(n)
    i = np.arange(w, n - w)
    turn[i] = np.abs((th[i] - th[i - w] + np.pi) % (2 * np.pi) - np.pi)
    thr = math.radians(ang_deg)
    out = []
    for k in range(w, n - w):
        if turn[k] < thr:
            continue
        lo, hi = max(w, k - 3 * w), min(n - w, k + 3 * w + 1)
        if turn[k] < turn[lo:hi].max():          # not a local maximum
            continue
        side = np.concatenate([turn[max(w, k - 4 * w):max(w, k - 2 * w)], turn[k + 2 * w:min(n - w, k + 4 * w)]])
        ref = side.max() if len(side) else 0.0
        if turn[k] >= ratio * max(ref, 1e-3):
            if not out or k - out[-1] > 2 * w:
                out.append(k)
    return out


def build_strokes(polys, eps):
    """Joins polylines through nodes of degree 2. Returns a list of (pts, closed)."""
    if not polys:
        return []
    E = np.array([p[[0, -1]] for p in polys]).reshape(-1, 2)   # 2 ends per polyline
    parent = list(range(len(E)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in cKDTree(E).query_pairs(eps):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    node = np.array([find(i) for i in range(len(E))])
    uniq, node = np.unique(node, return_inverse=True)
    pos = np.zeros((len(uniq), 2))
    np.add.at(pos, node, E)
    pos /= np.bincount(node, minlength=len(uniq))[:, None]
    adj = [[] for _ in uniq]
    for k in range(len(polys)):
        u, v = node[2 * k], node[2 * k + 1]
        adj[u].append(k)
        adj[v].append(k)
    deg = np.array([len(a) for a in adj])
    used = np.zeros(len(polys), bool)

    def oriented(k, start):
        p = polys[k].copy()
        if node[2 * k] != start:
            p = p[::-1]
        p[0], p[-1] = pos[start], pos[node[2 * k + 1] if node[2 * k] == start else node[2 * k]]
        return p

    def other(k, n_):
        return node[2 * k + 1] if node[2 * k] == n_ else node[2 * k]

    def walk(start, k):
        chain = [oriented(k, start)]
        used[k] = True
        cur = other(k, start)
        while deg[cur] == 2 and cur != start:
            nxt = [e for e in adj[cur] if not used[e]]
            if not nxt:
                break
            k = nxt[0]
            chain.append(oriented(k, cur)[1:])
            used[k] = True
            cur = other(k, cur)
        pts = np.concatenate(chain)
        return pts, bool(cur == start and len(chain) >= 1 and deg[start] == 2)

    strokes = []
    for n_ in range(len(uniq)):
        if deg[n_] != 2:
            for k in adj[n_]:
                if not used[k]:
                    strokes.append(walk(n_, k))
    for k in range(len(polys)):          # what is left: closed cycles
        if not used[k]:
            strokes.append(walk(node[2 * k], k))
    return strokes


def merge_double(strokes, ink, to_img, max_sep, dark_frac, step, removed=None, min_half=3.5):
    """Pairs of strokes with solid ink between them on the raster -> the middle line. ink: bool mask (H, W).

    removed (list): the points of the edges replaced by a middle line are appended to it, only where the ink at the
    middle line is min_half px thick or more (half width; 3.5 = the widest training line, 7 px): below that the pair
    is two real lines close to each other more often than one thick line."""
    half = None
    if ink is None or len(strokes) < 2:
        return strokes, 0
    H, W = ink.shape
    R = [resample(p, step) for p, _ in strokes]
    lens = np.array([poly_len(r) for r in R])
    order = np.argsort(lens)                 # the shorter ones look for a longer partner
    alive = np.ones(len(strokes), bool)
    allp = np.concatenate(R)
    lab = np.concatenate([np.full(len(r), i) for i, r in enumerate(R)])
    tree = cKDTree(allp)
    new = {i: strokes[i] for i in range(len(strokes))}
    merged = 0
    def tangents(Q):
        g = np.gradient(Q, axis=0)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)

    for i in order:
        if not alive[i] or len(R[i]) < 6 or lens[i] < 2 * max_sep:
            continue
        cand = tree.query_ball_point(R[i], max_sep)
        cnt = {}
        for row in cand:
            for j in set(lab[row]):
                if j != i and alive[j]:
                    cnt[j] = cnt.get(j, 0) + 1
        if not cnt:
            continue
        j = max(cnt, key=cnt.get)
        if cnt[j] < 0.7 * len(R[i]) or lens[j] < lens[i]:
            continue
        tj = cKDTree(R[j])
        dd, jj = tj.query(R[i])
        near = dd <= max_sep
        if near.mean() < 0.7:
            continue
        # the edges of one line are parallel; a perpendicular branch near a junction is not
        cos = np.abs((tangents(R[i])[near] * tangents(R[j])[jj[near]]).sum(1))
        if np.median(cos) < 0.9:
            continue
        mid = 0.5 * (R[i][near] + R[j][jj[near]])
        xy = to_img(mid)
        xi = np.clip(np.round(xy[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(xy[:, 1]).astype(int), 0, H - 1)
        if ink[yi, xi].mean() < dark_frac:   # a white gap between them -> two real lines
            continue
        # move the matching part of the longer stroke to the middle, drop the shorter one
        Pj = R[j].copy()
        di, ii = cKDTree(R[i]).query(Pj)
        sel = di <= max_sep
        Pj[sel] = 0.5 * (Pj[sel] + R[i][ii[sel]])
        if strokes[j][1]:                    # closed: end = start (both averaged)
            Pj[-1] = Pj[0]
        else:
            Pj[0], Pj[-1] = R[j][0], R[j][-1]    # the ends stay at the graph nodes
        if removed is not None:
            if half is None:
                half = ndimage.distance_transform_edt(ink)
            if np.median(half[yi, xi]) >= min_half:
                removed += [R[i][near], R[j][sel]]
        new[j] = (Pj, strokes[j][1])
        R[j] = Pj
        alive[i] = False
        merged += 1
    return [new[i] for i in range(len(strokes)) if alive[i]], merged


def snap_hv(stroke_pieces, deg_tol, max_move, fitter):
    """Snaps almost horizontal / vertical segments by moving their shared ends (≤ max_move)."""
    # shared vertices: the key is the rounded position
    def key(p):
        return (round(float(p[0]), 3), round(float(p[1]), 3))

    verts = {}
    for pieces in stroke_pieces:
        for m, P in pieces:
            for p in (P[0], P[-1]):
                verts.setdefault(key(p), np.array(p, float))
    delta = {k: [] for k in verts}
    tan = math.tan(math.radians(deg_tol))
    for pieces in stroke_pieces:
        for m, P in pieces:
            if m["type"] != "L":
                continue
            a, b = P[0], P[-1]
            dx, dy = b - a
            if abs(dx) > 1e-9 and abs(dy) <= tan * abs(dx):      # almost horizontal
                y = 0.5 * (a[1] + b[1])
                if abs(a[1] - y) <= max_move:
                    delta[key(a)].append((1, y))
                    delta[key(b)].append((1, y))
            elif abs(dy) > 1e-9 and abs(dx) <= tan * abs(dy):    # almost vertical
                x = 0.5 * (a[0] + b[0])
                if abs(a[0] - x) <= max_move:
                    delta[key(a)].append((0, x))
                    delta[key(b)].append((0, x))
    newpos = {}
    for k, lst in delta.items():
        p = verts[k].copy()
        for ax in (0, 1):
            vals = [v for a_, v in lst if a_ == ax]
            if vals:
                p[ax] = float(np.mean(vals))
        newpos[k] = p
    out, n_snapped = [], 0
    for pieces in stroke_pieces:
        res = []
        for m, P in pieces:
            a, b = newpos[key(P[0])], newpos[key(P[-1])]
            if np.allclose(a, P[0]) and np.allclose(b, P[-1]):
                res.append((m, P))
                continue
            n_snapped += 1
            Q = P.copy()
            Q[0], Q[-1] = a, b
            if m["type"] == "L":
                m2 = fit_line(Q, a, b, fitter.step)
            elif m["type"] == "A":
                m2 = fit_arc(Q, a, b, fitter.step) or fit_cubic(Q, a, b, fitter.step) or fit_line(Q, a, b, fitter.step)
            else:
                m2 = fit_cubic(Q, a, b, fitter.step) or fit_line(Q, a, b, fitter.step)
            res.append((m2, Q))
        out.append(res)
    return out, n_snapped
