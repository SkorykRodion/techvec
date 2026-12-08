"""
Level 2 ablation figure: chamfer and HD95 against segments per drawing over the cost per primitive lambda.

    uv run techvec level2 --images runs/light_v2/input --exp l2sweep --limit 10 --lams 0.5,1,2,4,8,16,64
    uv run techvec eval geometry --gt data/abc_ds_test --runs runs/l2sweep_l1 runs/l2sweep_b0 runs/l2sweep_a_lam* ... --out sweep.csv
    uv run python scripts/tables/plot_lambda_sweep.py sweep.csv --exp l2sweep --lams 0.5,1,2,4,8,16,64 --out sweep.png

One line per method (A, B), lambda labelled at the ends; L1 and B0 as reference points. A reference far to the
right of the curves (B0) is marked at the edge with its value.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = {"a": ("A: level 1 + energy", "#2a78d6", (-8, -14)), "b": ("B: field decomposition + energy", "#eb6834", (6, 6))}
REFS = {"l1": ("L1", "o"), "b0": ("B0", "s")}


def plot_sweep(rows, exp, lams, path):
    pts_all = {m: [(float(rows[f"{exp}_{m}_lam{lam:g}"]["segs"]), lam) for lam in lams if f"{exp}_{m}_lam{lam:g}" in rows]
               for m in SERIES}
    xs = [x for v in pts_all.values() for x, _ in v] + ([float(rows[f"{exp}_l1"]["segs"])] if f"{exp}_l1" in rows else [])
    x0, x1 = min(xs), max(xs)
    pad = 0.08 * (x1 - x0 + 1)
    x0, x1 = x0 - pad, x1 + pad
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (metric, label) in zip(axs, (("chamfer", "chamfer, px"), ("hd95", "HD95, px"))):
        for m, (name, color, off) in SERIES.items():
            pts = [(float(rows[f"{exp}_{m}_lam{lam:g}"]["segs"]), float(rows[f"{exp}_{m}_lam{lam:g}"][metric]), lam)
                   for lam in lams if f"{exp}_{m}_lam{lam:g}" in rows]
            if not pts:
                continue
            x, y, lam = zip(*pts)
            ax.plot(x, y, "-o", color=color, lw=2, ms=6, label=name, zorder=3,
                    markeredgecolor="white", markeredgewidth=1.5)
            for i in (0, len(pts) - 1):
                ax.annotate(f"λ={lam[i]:g}", (x[i], y[i]), textcoords="offset points", xytext=off,
                            fontsize=8, color=MUTED)
        for m, (name, marker) in REFS.items():
            r = rows.get(f"{exp}_{m}")
            if not r:
                continue
            x, y = float(r["segs"]), float(r[metric])
            if x <= x1:
                ax.plot(x, y, marker, color=MUTED, ms=7, zorder=2, markerfacecolor="white", markeredgewidth=1.5)
                ax.annotate(name, (x, y), textcoords="offset points", xytext=(6, -10), fontsize=8, color=INK)
            else:                                     # off the chart to the right: value at the edge
                ax.annotate(f"{name}: {x:.0f} segments, {y:.3f} →", (x1, y), textcoords="offset points",
                            xytext=(-4, 0), ha="right", va="center", fontsize=8, color=INK)
        ax.set_xlim(x0, x1)
        ax.set_xlabel("segments per drawing", color=INK)
        ax.set_ylabel(label, color=INK)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(MUTED)
        ax.tick_params(colors=MUTED)
    h, labels = axs[0].get_legend_handles_labels()
    fig.legend(h, labels, fontsize=9, frameon=False, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_csv", type=Path, help="techvec eval output over the sweep runs")
    ap.add_argument("--exp", required=True, help="the --exp of techvec level2")
    ap.add_argument("--lams", required=True, help="comma-separated lambdas")
    ap.add_argument("--out", type=Path, required=True, help="PNG")
    a = ap.parse_args()
    with open(a.eval_csv) as f:
        rows = {r["exp"]: r for r in csv.DictReader(f) if r["brush"] == "all"}
    plot_sweep(rows, a.exp, [float(x) for x in a.lams.split(",")], a.out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
