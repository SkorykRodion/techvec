"""
Seconds per stage and drawing from runs of `techvec level2` (runs/<exp>_<method>/stats/<style>.csv) ->
mean / median / 90th percentile / max per stage. The network stages are read from the first run.

    uv run python scripts/tables/timing_table.py runs/l2full_l1 runs/l2full_a runs/l2full_b0 runs/l2full_b --out timing.csv
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np

STAGES = [("t_networks", "networks"), ("t_topology", "topology repair"), ("t_strokes", "stroke grouping")]
COLS = ["stage", "images", "mean_s", "median_s", "p90_s", "max_s"]


def run_label(name):
    m = re.match(r"D\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d-(.+)", name)
    return m.group(1) if m else name


def records(run: Path) -> list[dict]:
    out = []
    for f in sorted((run / "stats").glob("*.csv")):
        with open(f) as fh:
            out += list(csv.DictReader(fh))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    for r in a.runs:
        recs = records(r)
        if not recs:
            continue
        cols = (STAGES if r == a.runs[0] else []) + [("seconds", run_label(r.name))]
        for key, label in cols:
            v = np.array([float(x[key]) for x in recs if x.get(key) not in (None, "")])
            if len(v):
                rows.append({"stage": label, "images": len(v), "mean_s": round(float(v.mean()), 2),
                             "median_s": round(float(np.median(v)), 2), "p90_s": round(float(np.percentile(v, 90)), 2),
                             "max_s": round(float(v.max()), 2)})
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
