"""
Geometric accuracy of a vectorization: predicted SVGs (runs/<exp>/svg/<style>/<name>.svg) against the labels of a
test set (<gt>/svg/<name>.svg, <gt>/labels/<name>.json). `techvec eval geometry`; the method that wrote the SVGs
does not matter.

Metrics (distances in px of the labels):
  chamfer       mean symmetric distance between the curves (lower is better)
  hd95          95th percentile of the distance, an outlier-robust Hausdorff distance
  P@t, R@t, F@t precision / recall / F1: share of predicted points within t px of the labels and the reverse
  paths, segs   paths and segments of the predicted SVG (compactness)
  nodes         end and control points: how much a person would edit
  seg_ratio     segs / primitives of the labels (1.0 = perfectly compact; even the labels' own SVG of polylines
                has about 6, arcs are split there: compare runs with each other)
  seg_ratio_dedup  the same with edges that coincide in projection counted once (dataprep.dedupe): the old labels
                duplicate about a third of the primitives, which lowers seg_ratio
  missing       images without an SVG: they count as 0 in P / R / F, while chamfer / hd95 average over the rest,
                so read missing together with them

  detail        recall @t of the small details of the labels, over the points of all drawings: short (primitive
                shorter than 15 px), small_curve (not a line, at most 12 px: a circle of r <= 6), close (a
                neighbouring line within 3 px, render.spacing.line_spacing); columns <group>_n (points) and
                <group>_R@t
  mask          P / F / chamfer also without the predicted points near text (_nt) and near any ink that is not in
                the labels (_ng), from <gt>/mask/<name>.png
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from techvec.dataprep.dedupe import find_duplicates, label_priority
from techvec.evaluation.svg_sample import (canvas_size, count_nodes, load_paths, mask_near, off_mask, sample_points,
                                           to_gt_frame)

DETAIL_SHORT, DETAIL_SMALL, DETAIL_CLOSE = 15.0, 12.0, 3.0      # px of the ground truth


def detail_groups(prims, step):
    """Ground-truth primitives (labels) -> {group: sample points} for the small-detail recall (--detail)."""
    from techvec.render.spacing import line_spacing
    spacing = line_spacing(prims)
    out = {"short": [], "small_curve": [], "close": []}
    for p, sp in zip(prims, spacing):
        P = np.asarray(p["pts"], float)
        if len(P) < 2:
            continue
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        length = seg.sum()
        t = np.concatenate([[0], np.cumsum(seg)])
        u = np.arange(0, length + 1e-9, step)
        S = np.stack([np.interp(u, t, P[:, 0]), np.interp(u, t, P[:, 1])], 1)
        if length <= DETAIL_SHORT:
            out["short"].append(S)
        if p.get("type") != "line" and (P.max(0) - P.min(0)).max() <= DETAIL_SMALL:
            out["small_curve"].append(S)
        if sp <= DETAIL_CLOSE:
            out["close"].append(S)
    return {g: (np.concatenate(v) if v else np.zeros((0, 2))) for g, v in out.items()}


def _detail(res, groups, pp, taus):
    """Hits within t of the prediction (pp in the ground-truth frame; None = nothing predicted) per group."""
    tree = cKDTree(pp) if pp is not None and len(pp) else None
    for g, G in groups.items():
        res[f"{g}_n"] = len(G)
        d = tree.query(G)[0] if tree is not None and len(G) else np.full(len(G), np.inf)
        for t in taus:
            res[f"{g}_hit@{t:g}"] = int((d <= t).sum())


def _masked(res, masks, pp, d_pg, d_gp, taus):
    """P, F and CD once more without the predicted points near text (_nt) / near any ink outside the ground truth (_ng)."""
    for k, near in masks.items():
        keep = off_mask(pp, near)
        d = d_pg[keep]
        res[f"chamfer_{k}"] = 0.5 * (d.mean() + d_gp.mean()) if len(d) else np.nan
        for t in taus:
            P, R = float((d <= t).mean()) if len(d) else 0.0, float((d_gp <= t).mean())
            res.update({f"P_{k}@{t:g}": P, f"F_{k}@{t:g}": 2 * P * R / (P + R) if P + R else 0.0})


def evaluate(pred_svg, gt_svg, gt_pts, gt_tree, n_gt_prims, taus, step, groups=None, masks=None):
    res = {}
    if pred_svg is None or not pred_svg.exists():
        res.update(missing=1, chamfer=np.nan, hd95=np.nan, paths=0, segs=0, nodes=0, seg_ratio=0.0)
        for t in taus:
            res.update({f"P@{t:g}": 0.0, f"R@{t:g}": 0.0, f"F@{t:g}": 0.0})
        for k in masks or {}:
            res.update({f"chamfer_{k}": np.nan, **{f"{m}_{k}@{t:g}": 0.0 for t in taus for m in "PF"}})
        if groups is not None:
            _detail(res, groups, None, taus)
        return res
    paths = load_paths(pred_svg)
    # the sampling step in the prediction's units that is `step` px of the labels
    (_, _, pvw, _), _ = canvas_size(pred_svg)
    (_, _, gvw, _), _ = canvas_size(gt_svg)
    pp = sample_points(paths, step * pvw / gvw)
    segs = sum(len(p) for p in paths)
    res.update(missing=0, paths=len(paths), segs=segs, nodes=count_nodes(paths),
               seg_ratio=segs / max(n_gt_prims, 1))
    if len(pp) == 0:
        res.update(chamfer=np.nan, hd95=np.nan)
        for t in taus:
            res.update({f"P@{t:g}": 0.0, f"R@{t:g}": 0.0, f"F@{t:g}": 0.0})
        for k in masks or {}:
            res.update({f"chamfer_{k}": np.nan, **{f"{m}_{k}@{t:g}": 0.0 for t in taus for m in "PF"}})
        if groups is not None:
            _detail(res, groups, None, taus)
        return res
    pp = to_gt_frame(pp, pred_svg, gt_svg)
    d_pg, _ = gt_tree.query(pp)              # prediction -> labels (precision)
    d_gp, _ = cKDTree(pp).query(gt_pts)      # labels -> prediction (recall)
    res["chamfer"] = 0.5 * (d_pg.mean() + d_gp.mean())
    res["hd95"] = max(np.percentile(d_pg, 95), np.percentile(d_gp, 95))
    for t in taus:
        P, R = float((d_pg <= t).mean()), float((d_gp <= t).mean())
        res.update({f"P@{t:g}": P, f"R@{t:g}": R, f"F@{t:g}": 2 * P * R / (P + R) if P + R else 0.0})
    if groups is not None:
        _detail(res, groups, pp, taus)
    if masks:
        _masked(res, masks, pp, d_pg, d_gp, taus)
    return res


def run_names(run: Path, style: str) -> set[str]:
    """Drawings a run was given: its inputs, or its SVGs when it has none."""
    d = run / "input" / style
    src = d.glob("*.png") if d.exists() else (run / "svg" / style).glob("*.svg")
    return {f.stem for f in src}


def common_names(runs: list[Path]) -> dict[str, set[str]]:
    """Per style, the drawings every run was given: runs are compared on the same drawings."""
    common = {}
    for run in runs:
        for sdir in (run / "svg").iterdir() if (run / "svg").exists() else []:
            if sdir.is_dir():
                names = run_names(run, sdir.name)
                common[sdir.name] = names if sdir.name not in common else common[sdir.name] & names
    return common


def geometry_table(gt: Path, runs: list[Path], taus, step: float, common: bool = True, detail: bool = False,
                   mask: bool = False) -> list[dict]:
    """Summary rows (per run and style, and "all"); per-image rows -> runs/<exp>/metrics_per_image.csv."""
    cache, mask_cache = {}, {}

    def gt_data(name):
        if name not in cache:
            g = gt / "svg" / f"{name}.svg"
            pts = sample_points(load_paths(g), step)
            n = n_dedup = 0
            groups = None
            lab = gt / "labels" / f"{name}.json"
            if lab.exists():
                prims = [p for p in json.loads(lab.read_text())["primitives"]
                         if p.get("in_gt", p.get("visible", True))]
                n = len(prims)
                if detail:
                    groups = detail_groups(prims, step)
                # labels from before the generator dropped edges that coincide in projection: count them once
                if any("dup" in p for p in prims):
                    n_dedup = sum(1 for p in prims if not p.get("dup", False))
                else:
                    n_dedup = n - int(find_duplicates([p["pts"] for p in prims], label_priority(prims)).sum())
            cache[name] = (g, pts, cKDTree(pts), n, n_dedup, groups)
        return cache[name]

    shared = common_names(runs) if common and len(runs) > 1 else {}
    if shared:
        print("common drawings: " + ", ".join(f"style {b}: {len(v)}" for b, v in sorted(shared.items())))
    summary = []
    for run in runs:
        rows = []
        for sdir in sorted((run / "svg").iterdir()) if (run / "svg").exists() else []:
            if not sdir.is_dir():
                continue
            style = sdir.name
            names = run_names(run, style)
            if shared:
                names &= shared.get(style, set())
            for name in sorted(names):
                if not (gt / "svg" / f"{name}.svg").exists():
                    continue
                g, pts, tree, n, n_dedup, groups = gt_data(name)
                if mask and name not in mask_cache:
                    mask_cache[name] = mask_near(gt / "mask" / f"{name}.png")
                r = evaluate(sdir / f"{name}.svg", g, pts, tree, n, taus, step, groups, mask_cache.get(name))
                r.update(exp=run.name, brush=style, name=name, gt_prims=n, gt_prims_dedup=n_dedup,
                         seg_ratio_dedup=r["segs"] / max(n_dedup, 1))
                rows.append(r)
        if not rows:
            print(f"{run}: no SVG to evaluate")
            continue
        metric_cols = [k for k in rows[0] if k not in ("exp", "brush", "name")]
        with open(run / "metrics_per_image.csv", "w") as f:
            cols = ["exp", "brush", "name"] + metric_cols
            f.write(",".join(cols) + "\n")
            for r in rows:
                f.write(",".join(str(r[c]) if not isinstance(r[c], float) else f"{r[c]:.5f}" for c in cols) + "\n")
        for style in sorted({r["brush"] for r in rows}) + ["all"]:
            sel = [r for r in rows if style == "all" or r["brush"] == style]
            agg = {"exp": run.name, "brush": style, "images": len(sel)}
            for c in metric_cols:
                if "_hit@" in c or c.endswith("_n") and c[:-2] in ("short", "small_curve", "close"):
                    continue                              # detail counts: summed below
                if c in ("missing", "paths", "segs", "nodes", "gt_prims", "gt_prims_dedup"):
                    agg[c] = float(np.nansum([r[c] for r in sel])) if c == "missing" else float(np.nanmean([r[c] for r in sel]))
                else:
                    agg[c] = float(np.nanmean([r[c] for r in sel]))
            if detail:                                    # recall over all points of the group, not per image
                for grp in ("short", "small_curve", "close"):
                    n_pts = sum(r.get(f"{grp}_n", 0) for r in sel)
                    agg[f"{grp}_n"] = float(n_pts)
                    for t in taus:
                        hits = sum(r.get(f"{grp}_hit@{t:g}", 0) for r in sel)
                        agg[f"{grp}_R@{t:g}"] = hits / n_pts if n_pts else float("nan")
            summary.append(agg)
    return summary
