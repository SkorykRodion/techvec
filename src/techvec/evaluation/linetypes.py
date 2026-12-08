"""
Line type classification (geometry.linetype) against the labels of a synthetic test set.

    uv run techvec linetypes --gt data/abc_ds_test --out runs/linetypes_oracle.csv

Oracle geometry: every primitive of the labels that is in the ground truth (in_gt), its exact points, the raster of
each style. Measures the classifier alone, without fitting errors: confusion matrix continuous / dashed and, for
dashed primitives classified as patterned, the error of the measured dash and gap against the drawn ones
(labels: style[<brush>]["dash"] = [dash, gap] px). The generator draws one patterned type (dashed hidden edges).

Threshold choice (--tune): profiles of a sample of the TRAINING labels are extracted once, every combination of
min_gap / max_cv_dash / max_cv_gap / solid_periods classifies them, and the one with the lowest balanced error
(false "patterned" on continuous primitives + misses on visible dashed ones of at least 3 periods) is printed;
the test set is then evaluated once with those values (--min_gap ... on the command line).

    uv run techvec linetypes --gt data/abc_ds_v2 --tune --limit 300 --out runs/linetypes_tune.csv

End to end (--runs): SVGs written by `techvec vectorize --linetypes` (runs/<exp>/svg/<brush>/<name>.svg, patterned
paths carry stroke-dasharray). Every ground-truth primitive is sampled; a sample takes the type of the nearest
predicted path within --match px; the primitive is predicted patterned when most of its matched samples are.

    uv run techvec linetypes --gt data/abc_ds_test --runs runs/lt_l1 runs/lt_a --out runs/linetypes_e2e.csv

A hidden edge often projects onto another edge (the bottom circle of a hole in a top view lies under the top
circle; several hidden edges stack on one line, their dashes out of phase): the image shows a solid line there and
"continuous" is the right answer. `covered` is the share of a primitive within max(1, width) px of any other
ground-truth primitive; the summary scores dashed primitives with covered < 0.5.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from scipy.spatial import cKDTree

from techvec.geometry.linetype import (classify_curve, classify_profile, ink_from_image, ink_profile,
                                       resample_px)
from techvec.config import save_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--styles", default="1,2,3")
    ap.add_argument("--limit", type=int, default=0, help="label files (0 = all)")
    ap.add_argument("--r", type=float, default=1.0, help="half width of the cross-section, px")
    ap.add_argument("--min_gap", type=float, default=1.0, help="shortest interior gap that counts, px")
    ap.add_argument("--max_cv_dash", type=float, default=None, help="regularity of the dashes (robust CV; off)")
    ap.add_argument("--max_cv_gap", type=float, default=None, help="regularity of the gaps (robust CV; off)")
    ap.add_argument("--solid_periods", type=float, default=3.0, help="on runs longer than this many periods are solid")
    ap.add_argument("--tune", action="store_true", help="grid search of the thresholds (use the training labels)")
    ap.add_argument("--runs", nargs="*", default=None, help="end to end: runs with SVGs from vectorize --linetypes")
    ap.add_argument("--match", type=float, default=2.0, help="end to end: max distance to a predicted path, px")
    ap.add_argument("--min_len", type=float, default=0.0, help="skip primitives shorter than this, px")
    ap.add_argument("--out", default="runs/linetypes_oracle.csv")
    a = ap.parse_args()
    gt = Path(a.gt)
    files = sorted((gt / "labels").glob("*.json"))
    if a.limit:                                       # an even sample over the whole set, not its first files
        files = files[::max(1, len(files) // a.limit)][:a.limit]
    kw = dict(min_gap=a.min_gap, max_cv_dash=a.max_cv_dash, max_cv_gap=a.max_cv_gap, solid_periods=a.solid_periods)
    if a.tune:
        return tune(gt, files, a)
    if a.runs:
        return end_to_end(gt, a)
    rows = []
    for f in files:
        lab = json.loads(f.read_text())
        for b in a.styles.split(","):
            png = gt / "png" / b / f"{f.stem}.png"
            if not png.exists():
                continue
            ink = ink_from_image(Image.open(png))
            # every ground-truth primitive drawn in this image, sampled, with its index (for "covered")
            drawn = [(k, resample_px(np.asarray(q["pts"], float), 0.5)) for k, q in enumerate(lab["primitives"])
                     if q.get("in_gt", q.get("visible", True)) and len(q["pts"]) > 1]
            owner = np.concatenate([np.full(len(S), k) for k, S in drawn]) if drawn else np.zeros(0, int)
            tree = cKDTree(np.concatenate([S for _, S in drawn])) if drawn else None
            for i, p in enumerate(lab["primitives"]):
                if not p.get("in_gt", p.get("visible", True)):
                    continue
                P = np.asarray(p["pts"], float)
                L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0
                if L < max(a.min_len, 1.0):
                    continue
                lt = classify_curve(ink, P, a.r, **kw)
                st = p.get("style", {}).get(b, {})
                covered = 0.0
                if tree is not None and p.get("line_type") == "dashed":
                    near = tree.query_ball_point(resample_px(P, 0.5), max(1.0, st.get("width") or 1.0))
                    covered = float(np.mean([any(owner[j] != i for j in nb) for nb in near]))
                dash = st.get("dash") or [0.0, 0.0]
                rows.append({"name": f.stem, "style": b, "prim": i, "length": round(L, 2),
                             "true": p.get("line_type", "continuous"), "pred": lt.kind,
                             "true_dash": dash[0], "true_gap": dash[1], "dash": round(lt.dash, 3),
                             "gap": round(lt.gap, 3), "period": round(lt.period, 3), "gaps": lt.gaps,
                             "width": st.get("width"), "covered": round(covered, 3)})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save_config(out.parent, {"gt": str(gt), "r": a.r, **kw, "min_len": a.min_len}, name=out.stem + ".config.yaml")
    summarize(rows, out.with_name(out.stem + "_summary.csv"))


def _write_rows(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {path}")


def summarize(rows, summary=None):
    """Prints the confusion matrix and recall by length; summary: CSV with one row per table line."""
    table = []
    rows = [r for r in rows if r["covered"] < 0.5]
    print(f"(dashed primitives under a solid line excluded; {len(rows)} primitives)")
    cm = Counter((r["true"], "patterned" if r["pred"] in ("dashed", "dashdot", "dashdotdot") else r["pred"])
                 for r in rows)
    trues = sorted({t for t, _ in cm})
    preds = ["continuous", "uncertain", "patterned", "mixed"]          # mixed: split into solid and patterned parts
    print(f"{'true / pred':12s}" + "".join(f"{p:>12s}" for p in preds))
    for t in trues:
        print(f"{t:12s}" + "".join(f"{cm[(t, p)]:12d}" for p in preds))
        table.append({"group": f"true {t}", "n": sum(cm[(t, p)] for p in preds),
                      **{p: cm[(t, p)] for p in preds}})
    tp = [r for r in rows if r["true"] == "dashed" and r["pred"] in ("dashed", "dashdot", "dashdotdot")]
    if tp:
        de = np.array([abs(r["dash"] - r["true_dash"]) / r["true_dash"] for r in tp if r["true_dash"]])
        ge = np.array([abs(r["gap"] - r["true_gap"]) / r["true_gap"] for r in tp if r["true_gap"]])
        pe = np.array([abs(r["period"] - r["true_dash"] - r["true_gap"]) / (r["true_dash"] + r["true_gap"])
                       for r in tp if r["period"] and r["true_dash"]])
        print(f"dashed found: dash rel. error median {np.median(de):.3f}, gap {np.median(ge):.3f}, "
              f"period (autocorrelation) {np.median(pe):.3f} on {len(pe)}/{len(tp)}; "
              f"as dashed {sum(r['pred'] == 'dashed' for r in tp)}/{len(tp)}")
        table.append({"group": "dashed found: median rel. error", "n": len(tp), "dash": round(np.median(de), 4),
                      "gap": round(np.median(ge), 4), "period": round(np.median(pe), 4)})
    dashed = [r for r in rows if r["true"] == "dashed"]
    if dashed:
        L = np.array([r["length"] / (r["true_dash"] + r["true_gap"]) for r in dashed])
        hit = np.array([r["pred"] in ("dashed", "dashdot", "dashdotdot") for r in dashed])
        part = np.array([r["pred"] == "mixed" for r in dashed])
        for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 5), (5, np.inf)):
            m = (L >= lo) & (L < hi)
            if m.any():
                print(f"  dashed, length {lo}-{hi:g} periods: {m.sum():5d}, recognised {hit[m].mean():.3f}, "
                      f"at least partly {(hit | part)[m].mean():.3f}")
                table.append({"group": f"dashed {lo}-{hi:g} periods", "n": int(m.sum()),
                              "recognised": round(hit[m].mean(), 4),
                              "at_least_partly": round((hit | part)[m].mean(), 4)})
    if summary and table:
        keys = list(dict.fromkeys(k for r in table for k in r))
        _write_rows(summary, [{k: r.get(k, "") for k in keys} for r in table])


def tune(gt, files, a):
    """Profiles once, then every threshold combination; lowest balanced error wins."""
    import itertools
    profs = []                                        # (profile, truth, length in periods)
    for f in files:
        lab = json.loads(f.read_text())
        for b in a.styles.split(","):
            png = gt / "png" / b / f"{f.stem}.png"
            if not png.exists():
                continue
            ink = ink_from_image(Image.open(png))
            drawn = [(k, resample_px(np.asarray(q["pts"], float), 0.5)) for k, q in enumerate(lab["primitives"])
                     if q.get("in_gt", q.get("visible", True)) and len(q["pts"]) > 1]
            if not drawn:
                continue
            owner = np.concatenate([np.full(len(S), k) for k, S in drawn])
            tree = cKDTree(np.concatenate([S for _, S in drawn]))
            for i, S in drawn:
                p = lab["primitives"][i]
                st = p.get("style", {}).get(b, {})
                truth = p.get("line_type", "continuous")
                per = 0.0
                if truth == "dashed":
                    near = tree.query_ball_point(S, max(1.0, st.get("width") or 1.0))
                    if np.mean([any(owner[j] != i for j in nb) for nb in near]) >= 0.5:
                        continue                      # under another line: not visible as dashed
                    dash = st.get("dash") or [0, 0]
                    per = (len(S) * 0.5) / max(dash[0] + dash[1], 1e-9)
                profs.append((ink_profile(ink, S, a.r), truth, per))
    print(f"{len(profs)} profiles from {len(files)} label files")
    grid = {"min_gap": [1.0, 1.5, 2.0], "max_cv_dash": [0.35, 0.45, 0.6, None], "max_cv_gap": [0.5, 0.6, 0.8, None],
            "solid_periods": [1.5, 2.0, 3.0]}
    results = []
    for vals in itertools.product(*grid.values()):
        kw = dict(zip(grid, vals))
        fp = n_cont = miss = n_dash = 0
        for prof, truth, per in profs:
            k = classify_profile(prof, 0.5, **kw).kind
            pat = k in ("dashed", "dashdot", "dashdotdot", "mixed")
            if truth == "continuous":
                n_cont += 1
                fp += pat
            elif per >= 3:
                n_dash += 1
                miss += not pat
        fpr, fnr = fp / max(n_cont, 1), miss / max(n_dash, 1)
        results.append({**kw, "fpr": round(fpr, 4), "miss": round(fnr, 4), "balanced": round((fpr + fnr) / 2, 4)})
    results.sort(key=lambda r: r["balanced"])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(results[0]))
        w.writeheader()
        w.writerows(results)
    save_config(out.parent, {"gt": str(gt), "files": len(files), "r": a.r, "profiles": len(profs)},
                name=out.stem + ".config.yaml")
    for r in results[:5]:
        print(r)
    print(f"-> {out}")


def svg_paths_with_type(svg_file, step):
    """(points (n, 2) in the SVG's user units, patterned flag per point) of every path."""
    import xml.etree.ElementTree as ET
    from svgpathtools import parse_path
    root = ET.parse(svg_file).getroot()
    P, flag = [], []
    for el in root.iter():
        if not el.tag.endswith("path") or not el.get("d"):
            continue
        pat = bool(el.get("stroke-dasharray"))
        try:
            path = parse_path(el.get("d"))
        except Exception:
            continue
        for seg in path:
            L = seg.length(error=1e-3)
            n = max(2, int(np.ceil(L / step)) + 1)
            z = np.array([seg.point(t) for t in np.linspace(0, 1, n)])
            P.append(np.stack([z.real, z.imag], 1))
            flag.append(np.full(n, pat))
    if not P:
        return np.zeros((0, 2)), np.zeros(0, bool)
    return np.concatenate(P), np.concatenate(flag)


def end_to_end(gt, a):
    from techvec.evaluation.svg_sample import canvas_size
    rows = []
    for run in map(Path, a.runs):
        for svg in sorted((run / "svg").glob("*/*.svg")):
            b, name = svg.parent.name, svg.stem
            lab_f = gt / "labels" / f"{name}.json"
            if not lab_f.exists():
                continue
            lab = json.loads(lab_f.read_text())
            (_, _, pvw, pvh), _ = canvas_size(svg)
            sx, sy = lab["width"] / pvw, lab["height"] / pvh
            Pp, fl = svg_paths_with_type(svg, 1.0 / max(sx, 1e-9) * 0.5)
            if not len(Pp):
                continue
            Pp = Pp * [sx, sy]
            tree_p = cKDTree(Pp)
            drawn = [(k, resample_px(np.asarray(q["pts"], float), 0.5)) for k, q in enumerate(lab["primitives"])
                     if q.get("in_gt", q.get("visible", True)) and len(q["pts"]) > 1]
            owner = np.concatenate([np.full(len(S), k) for k, S in drawn])
            tree_g = cKDTree(np.concatenate([S for _, S in drawn]))
            for i, S in drawn:
                p = lab["primitives"][i]
                st = p.get("style", {}).get(b, {})
                truth = p.get("line_type", "continuous")
                if truth != "continuous":
                    near = tree_g.query_ball_point(S, max(1.0, st.get("width") or 1.0))
                    if np.mean([any(owner[j] != i for j in nb) for nb in near]) >= 0.5:
                        continue
                d, j = tree_p.query(S, distance_upper_bound=a.match)
                hit = d <= a.match
                if hit.sum() < 0.5 * len(S):
                    pred = "missed"
                else:
                    pred = "patterned" if fl[j[hit]].mean() > 0.5 else "continuous"
                dash = st.get("dash") or [0.0, 0.0]
                rows.append({"run": run.name, "style": b, "name": name, "prim": i, "true": truth, "pred": pred,
                             "length": round(len(S) * 0.5, 1), "periods": round(len(S) * 0.5 / max(sum(dash[:2]), 1e-9), 2)
                             if truth != "continuous" else 0.0})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save_config(out.parent, {"gt": str(gt), "runs": a.runs, "match": a.match}, name=out.stem + ".config.yaml")
    table = []
    for run in a.runs:
        rr = [r for r in rows if r["run"] == Path(run).name]
        cm = Counter((r["true"], r["pred"]) for r in rr)
        print(f"== {Path(run).name}")
        print(f"{'true / pred':12s}" + "".join(f"{p:>12s}" for p in ("continuous", "patterned", "missed")))
        for t in sorted({r["true"] for r in rr}):
            print(f"{t:12s}" + "".join(f"{cm[(t, p)]:12d}" for p in ("continuous", "patterned", "missed")))
        for t in sorted({r["true"] for r in rr}):
            table.append({"run": Path(run).name, "group": f"true {t}", "n": sum(r["true"] == t for r in rr),
                          **{p: cm[(t, p)] for p in ("continuous", "patterned", "missed")}})
        long_ = [r for r in rr if r["true"] != "continuous" and r["periods"] >= 3]
        if long_:
            rec = np.mean([r['pred'] == 'patterned' for r in long_])
            print(f"  dashed >= 3 periods: {len(long_)}, patterned {rec:.3f}")
            table.append({"run": Path(run).name, "group": "dashed >= 3 periods", "n": len(long_),
                          "patterned": sum(r['pred'] == 'patterned' for r in long_), "recall": round(rec, 4)})
    print(f"-> {out}")
    if table:
        keys = list(dict.fromkeys(k for r in table for k in r))
        _write_rows(out.with_name(out.stem + "_summary.csv"), [{k: r.get(k, "") for k in keys} for r in table])
