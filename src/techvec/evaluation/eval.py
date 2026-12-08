"""
`techvec eval geometry|topology --gt TEST_SET --runs RUN... --out CSV`: runs (runs/<exp>/svg/<style>/*.svg)
against the labels of a synthetic test set. CPU only.

    geometry    accuracy and compactness: chamfer, HD95, P / R / F@t, segments, nodes (evaluation.metrics);
                --detail: recall of small details, --mask: also without ink that is not in the labels
    topology    connected junctions and false free ends (evaluation.topology); --self: also the labels' own SVG

    uv run techvec eval geometry --gt data/abc_ds_test --runs runs/base_seed0 runs/abl_full --out eval.csv
    uv run techvec eval topology --gt data/abc_ds_test --runs runs/base_seed0 runs/abl_full --self --out topo.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path


def write_table(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(",".join(rows[0]) + "\n")
        f.writelines(",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r.values()) + "\n"
                     for r in rows)


def print_geometry(rows, taus):
    show = ["exp", "brush", "images", "missing", "chamfer", "hd95"] + [f"F@{t:g}" for t in taus] + \
           ["segs", "nodes", "seg_ratio"]
    print(" | ".join(f"{c:>10s}" for c in show))
    for s in rows:
        print(" | ".join(f"{s[c]:>10.4f}" if isinstance(s[c], float) else f"{s[c]!s:>10s}" for c in show))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="metrics", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--gt", type=Path, required=True, help="test set with svg/ and labels/")
    common.add_argument("--runs", type=Path, nargs="+", required=True, help="run folders runs/<exp>")
    common.add_argument("--out", type=Path, required=True, help="summary CSV")
    common.add_argument("--mask", action="store_true",
                        help="also without ink that is not in the labels (<gt>/mask/<name>.png)")
    g = sub.add_parser("geometry", parents=[common], help="accuracy and compactness")
    g.add_argument("--taus", default="1,2", help="distance thresholds of P / R / F, px")
    g.add_argument("--step", type=float, default=0.5, help="sampling step along the curves, px")
    g.add_argument("--no_common", action="store_true",
                   help="every run on all its drawings (default: only the drawings all runs have)")
    g.add_argument("--detail", action="store_true", help="recall of small details (short / small_curve / close)")
    t = sub.add_parser("topology", parents=[common], help="connected junctions and free ends")
    t.add_argument("--limit", type=int, default=0, help="drawings per style (0 = all)")
    t.add_argument("--self", action="store_true", help="also score the labels' own SVG (the ceiling)")
    a = ap.parse_args()

    gt = a.gt.expanduser()
    if a.metrics == "geometry":
        from techvec.evaluation.metrics import geometry_table
        taus = [float(x) for x in a.taus.split(",")]
        rows = geometry_table(gt, a.runs, taus, a.step, common=not a.no_common, detail=a.detail, mask=a.mask)
        if rows:
            write_table(a.out, rows)
            print_geometry(rows, taus)
            print(f"\n-> {a.out} (summary), runs/<exp>/metrics_per_image.csv (per image)")
    else:
        from techvec.evaluation.topology import topology_table
        rows = topology_table(gt, a.runs, a.limit, a.self, a.mask)
        if rows:
            write_table(a.out, rows)
            print(f"-> {a.out}")
