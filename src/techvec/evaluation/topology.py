"""Topological correctness of a vectorization against the labels of a synthetic test set: `techvec eval topology`.

Measured on the drawn geometry, not on the SVG structure: a polyline, a chain of arcs or separate primitives that
draw the same connected figure score the same. Units: px of the ground truth.

  junctions   ground-truth points where ends of primitives meet (corner) or an end touches another line (T); a smooth
              continuation (two branches, > 150 degrees apart) is not a junction, nor a crossing without ends
  J_cov       share of junctions with every branch drawn (a predicted point within MATCH px of the branch, R px away)
  J_conn@e    of these, share whose branches belong to one connected figure inside the disk around the junction
              (points closer than e px are joined): the topology alone, without missed lines
  J_rec@e     J_cov and J_conn together, of all junctions
  ends@e      free ends in the prediction: an end of a path with nothing else drawn within e px
  false_ends@e  free ends with no free end of the ground truth within END_MATCH px (gaps and spurious branches),
              per drawing
  false_ends_ng@e  the same without ends near ink that is not in the labels (<gt>/mask, as in eval geometry)
Caveats: outlines (Potrace) are closed and have no free ends; a line that is missing altogether lowers J_cov only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from techvec.evaluation.svg_sample import canvas_size, load_paths, mask_near, off_mask, sample_points, to_gt_frame

STEP, R, MATCH, END_MATCH = 0.25, 4.0, 2.0, 3.0
EPS = (0.5, 1.0)


def components(P, eps):
    if not len(P):
        return np.zeros(0, int)
    ij = cKDTree(P).query_pairs(eps, output_type="ndarray")
    g = coo_matrix((np.ones(len(ij)), (ij[:, 0], ij[:, 1])), shape=(len(P), len(P)))
    return connected_components(g, directed=False)[1]


def clusters(P, d):
    """Mean point of every group of points closer than d."""
    c = components(P, d)
    return np.array([P[c == k].mean(0) for k in range(c.max() + 1)]) if len(P) else np.zeros((0, 2))


def resample(P, step=STEP):
    P = np.asarray(P, float)
    t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    u = np.linspace(0, t[-1], max(2, int(np.ceil(t[-1] / step)) + 1))
    return np.stack([np.interp(u, t, P[:, 0]), np.interp(u, t, P[:, 1])], 1)


def free_ends(curves, eps):
    """Ends of open curves with nothing drawn within eps (the curve's own last 2 eps + 1 px do not count)."""
    curves = [c for c in curves if len(c) >= 2]
    if not curves:
        return np.zeros((0, 2))
    A = np.concatenate(curves)
    owner = np.concatenate([np.full(len(c), i) for i, c in enumerate(curves)])
    arc = [np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]) for c in curves]
    S = np.concatenate(arc)
    tree, out, own = cKDTree(A), [], 2 * eps + 1
    for i, c in enumerate(curves):
        L = arc[i][-1]
        for p, s in ((c[0], 0.0), (c[-1], L)):
            near = np.asarray(tree.query_ball_point(p, eps), int)
            if not len(near) or ((owner[near] != i) | (np.abs(S[near] - s) > own)).sum() == 0:
                out.append(p)
    return np.array(out) if out else np.zeros((0, 2))


def gt_junctions(curves):
    """[(point, branch points at distance R)] of the ground truth."""
    A = np.concatenate(curves)
    tree = cKDTree(A)
    out = []
    for c in clusters(np.concatenate([[k[0], k[-1]] for k in curves]), 1.0):
        D = A[tree.query_ball_point(c, R + 0.5)]
        if not len(D):
            continue
        comp = components(D, 0.5)
        d = np.linalg.norm(D - c, axis=1)
        ring = D[(np.abs(d - R) <= 0.3) & np.isin(comp, np.unique(comp[d <= 1.0]))]
        if len(ring) < 2:
            continue
        B = clusters(ring, 0.8)
        if len(B) < 2:
            continue
        if len(B) == 2:
            u, v = B[0] - c, B[1] - c
            if u @ v / (np.linalg.norm(u) * np.linalg.norm(v)) < np.cos(np.radians(150)):
                continue
        out.append((c, B))
    return out


def pred_curves(svg, gt_svg):
    """Open and closed curves of an SVG as point lists in the ground-truth frame."""
    k = canvas_size(svg)[0][2] / canvas_size(gt_svg)[0][2]
    out = []
    for p in load_paths(svg):
        for sub in p.continuous_subpaths():
            pts = sample_points([sub], STEP * k)
            if len(pts) >= 2:
                out.append(to_gt_frame(pts, svg, gt_svg))
    return out


def evaluate(curves, junctions, gt_ends, near=None):
    res = {"junctions": len(junctions), "cov": 0}
    A = np.concatenate(curves) if curves else np.zeros((0, 2))
    tree = cKDTree(A) if len(A) else None
    for e in EPS:
        res[f"conn@{e:g}"] = 0
    for c, B in junctions:
        D = A[tree.query_ball_point(c, R + MATCH)] if tree is not None else A
        if not len(D):
            continue
        hit = [np.linalg.norm(D - b, axis=1) <= MATCH for b in B]
        if not all(h.any() for h in hit):
            continue
        res["cov"] += 1
        for e in EPS:
            comp = components(D, e)
            if set.intersection(*[set(comp[h]) for h in hit]):
                res[f"conn@{e:g}"] += 1
    for e in EPS:
        E = free_ends(curves, e)
        G = gt_ends[e]
        res[f"ends@{e:g}"] = len(E)
        res[f"false_ends@{e:g}"] = int((cKDTree(G).query(E)[0] > END_MATCH).sum()) if len(G) and len(E) else len(E)
        if near is not None:
            K = E[off_mask(E, near)] if len(E) else E
            res[f"false_ends_ng@{e:g}"] = int((cKDTree(G).query(K)[0] > END_MATCH).sum()) if len(G) and len(K) else len(K)
    return res


def gt_load(gt, name):
    prims = [p for p in json.loads((gt / "labels" / f"{name}.json").read_text())["primitives"]
             if p.get("in_gt", p.get("visible", True)) and len(p["pts"]) >= 2]
    curves = [resample(p["pts"]) for p in prims]
    return curves, gt_junctions(curves), {e: free_ends(curves, e) for e in EPS}


def summarize(rows):
    s = {k: sum(r[k] for r in rows) for k in rows[0]}
    n, out = len(rows), {"images": len(rows), "junctions": s["junctions"]}
    out["J_cov"] = s["cov"] / max(s["junctions"], 1)
    for e in EPS:
        out[f"J_conn@{e:g}"] = s[f"conn@{e:g}"] / max(s["cov"], 1)
        out[f"J_rec@{e:g}"] = s[f"conn@{e:g}"] / max(s["junctions"], 1)
        out[f"ends@{e:g}"] = s[f"ends@{e:g}"] / n
        out[f"false_ends@{e:g}"] = s[f"false_ends@{e:g}"] / n
        if f"false_ends_ng@{e:g}" in s:
            out[f"false_ends_ng@{e:g}"] = s[f"false_ends_ng@{e:g}"] / n
    return out


def topology_table(gt: Path, runs: list[Path], limit: int = 0, labels_too: bool = False,
                   mask: bool = False) -> list[dict]:
    """One row per run (and "ground_truth": the labels' own SVG, the ceiling, with labels_too)."""
    cache, table = {}, []

    def get(n):
        if n not in cache:
            cache[n] = gt_load(gt, n)
        return cache[n]

    for run in runs:
        rows = []
        for b in sorted(p for p in (run / "svg").iterdir() if p.is_dir()):
            src = run / "input" / b.name
            names = sorted({f.stem for f in (src.glob("*.png") if src.exists() else b.glob("*.svg"))})
            for n in names[:limit or None]:
                g = gt / "svg" / f"{n}.svg"
                if not g.exists():
                    continue
                _, J, E = get(n)
                f = b / f"{n}.svg"
                rows.append(evaluate(pred_curves(f, g) if f.exists() else [], J, E,
                                     mask_near(gt / "mask" / f"{n}.png")["ng"] if mask else None))
        if rows:
            table.append({"exp": run.name, **summarize(rows)})
            print(table[-1], flush=True)
    if labels_too and cache:
        rows = [evaluate(pred_curves(gt / "svg" / f"{n}.svg", gt / "svg" / f"{n}.svg"), *get(n)[1:]) for n in cache]
        table.append({"exp": "ground_truth", **summarize(rows)})
        print(table[-1])
    return table
