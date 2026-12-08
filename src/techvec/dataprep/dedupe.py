"""
Edges that coincide in a projection: a hidden edge right behind a visible one, the two silhouettes of a cylinder
seen end-on, edges of adjacent faces that project onto one line. They are one line on the drawing but several
primitives in the labels, which inflates the ground-truth primitive count (seg_ratio) and asks the network for
the same line twice. Pure NumPy / SciPy: used by `techvec compose` and the evaluation.

    dup = find_duplicates([p["pts"] for p in prims], priority)

A primitive is a duplicate when at least `frac` of its length lies within `eps` px of primitives kept before it
(priority order: visible before hidden, then longer first). Partly overlapping edges are kept.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def _samples(pts, step):
    P = np.asarray(pts, float)
    if len(P) < 2:
        return P
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(d)])
    if s[-1] < 1e-9:
        return P[:1]
    t = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1))
    return np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)


def find_duplicates(polylines, priority=None, eps=0.5, frac=0.95, step=0.5):
    """polylines: list of (n, 2) point lists in px. priority: sort key per primitive (lower = kept first);
    default: longer first. Returns a boolean array, True for duplicates."""
    S = [_samples(p, step) for p in polylines]
    lengths = [float(np.linalg.norm(np.diff(s, axis=0), axis=1).sum()) if len(s) > 1 else 0.0 for s in S]
    if priority is None:
        priority = [-L for L in lengths]
    order = sorted(range(len(S)), key=lambda i: (priority[i], -lengths[i], i))
    dup = np.zeros(len(S), bool)
    kept_pts = []
    tree, n_tree = None, 0
    for i in order:
        if not len(S[i]):
            continue
        if kept_pts:
            if tree is None or n_tree != len(kept_pts):
                tree, n_tree = cKDTree(np.concatenate(kept_pts)), len(kept_pts)
            d, _ = tree.query(S[i], distance_upper_bound=eps + 1e-9)
            if (d <= eps).mean() >= frac:
                dup[i] = True
                continue
        kept_pts.append(S[i])
    return dup


def label_priority(prims):
    """Visible before hidden, continuous before dashed (the line that is actually drawn on top)."""
    return [(0 if p.get("visible", True) else 1) for p in prims]
