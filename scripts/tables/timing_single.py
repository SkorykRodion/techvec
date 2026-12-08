"""
Seconds of one drawing in one process (tbl:timing). The drawings: for every level-2 method, the median and the 95th
percentile drawing of its run on the whole test set (runs/<prefix>l2full_<method>, made with several processes).

    pick:  uv run python scripts/tables/timing_single.py pick runs/l2full --images runs/base_seed0/input --out DIR
           -> DIR/<style>/<name>.png, links to the inputs of the median / p95 drawings of l1, a, b0, b
    table: uv run python scripts/tables/timing_single.py table runs/l2full runs/timing1p --out timing_single.csv
           -> method, drawing (median / p95), its name and seconds (full-set run and one process); network stages:
              mean over the picked drawings
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

METHODS = ["l1", "a", "b0", "b"]
STAGES = ["t_networks", "t_topology", "t_strokes"]


def stats(run: Path) -> dict[str, dict]:
    out = {}
    for f in sorted((run / "stats").glob("*.csv")):
        with open(f) as fh:
            for r in csv.DictReader(fh):
                out[f"{r['brush']}/{r['name']}"] = r
    return out


def picks(full: str) -> dict[str, dict[str, str]]:
    """{method: {"median": key, "p95": key}}: the drawing whose seconds are nearest to the percentile."""
    out = {}
    for m in METHODS:
        st = stats(Path(f"{full}_{m}"))
        keys = list(st)
        s = np.array([float(st[k]["seconds"]) for k in keys])
        out[m] = {q: keys[int(np.argmin(abs(s - np.percentile(s, p))))] for q, p in (("median", 50), ("p95", 95))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pick", "table"])
    ap.add_argument("full", help="runs/<prefix>l2full (without _<method>)")
    ap.add_argument("single", nargs="?", help="runs/<prefix>timing1p (table only)")
    ap.add_argument("--images", type=Path, help="input folder of the full-set run (pick only)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    p = picks(a.full)
    if a.cmd == "pick":
        for m in p.values():
            for key in m.values():
                style, name = key.split("/")
                d = a.out / style
                d.mkdir(parents=True, exist_ok=True)
                link = d / f"{name}.png"
                if not link.exists():
                    link.symlink_to((a.images / style / f"{name}.png").resolve())
        return
    full = {m: stats(Path(f"{a.full}_{m}")) for m in METHODS}
    single = {m: stats(Path(f"{a.single}_{m}")) for m in METHODS}
    rows = []
    for m in METHODS:
        for q, key in p[m].items():
            rows.append({"stage": m, "drawing": q, "name": key, "seconds_full_run": full[m][key]["seconds"],
                         "seconds_one_process": single[m][key]["seconds"]})
    keys = list(single["l1"])
    for s in STAGES:
        rows.append({"stage": s, "drawing": f"mean of {len(keys)}", "name": "",
                     "seconds_full_run": f"{np.mean([float(full['l1'][k][s]) for k in keys]):.3f}",
                     "seconds_one_process": f"{np.mean([float(single['l1'][k][s]) for k in keys]):.3f}"})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
