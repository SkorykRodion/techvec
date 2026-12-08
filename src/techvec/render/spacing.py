"""Distance from each line of a drawing to its nearest other line (limits line width so close lines stay apart)."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree


def _sample(pts, step=1.0):
    pts = np.asarray(pts, float)
    out = [pts[:1]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        t = np.linspace(0, 1, n + 1)[1:, None]
        out.append(a + (b - a) * t)
    return np.concatenate(out)


def line_spacing(prims, junction_r=8.0, coincide=1.0, q=10):
    """For each primitive: distance to the nearest OTHER line (q-th percentile of its sample points).

    Points closer than junction_r to any primitive end are skipped (lines meet there by design), and so are
    distances below `coincide` (coinciding lines, e.g. a hidden edge behind a visible one, are drawn as one anyway).
    Returns an array of len(prims); inf = no limit."""
    n = len(prims)
    res = np.full(n, np.inf)
    if n < 2:
        return res
    P, lab, ends = [], [], []
    for i, pr in enumerate(prims):
        smp = _sample(pr["pts"])
        P.append(smp)
        lab.append(np.full(len(smp), i))
        ends += [pr["pts"][0], pr["pts"][-1]]
    P, lab = np.concatenate(P), np.concatenate(lab)
    d_end, _ = cKDTree(np.asarray(ends, float)).query(P)
    keep = d_end > junction_r
    if keep.sum() == 0:
        return res
    k = min(32, len(P))
    dd, ii = cKDTree(P).query(P[keep], k=k)
    L = lab[ii]                                   # primitive of each neighbour
    other = L != lab[keep][:, None]
    # a line this point lies on (closer than coincide) is dropped from the neighbours entirely
    coin = np.where(other & (dd < coincide), L, -1)
    on_coincident = (L[:, :, None] == coin[:, None, :]).any(2)
    ok = other & ~on_coincident
    near = np.where(ok, dd, np.inf).min(1)
    lk = lab[keep]
    for i in range(n):
        v = near[(lk == i) & np.isfinite(near)]
        if len(v) >= 3:
            res[i] = float(np.percentile(v, q))
    return res
