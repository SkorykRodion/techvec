"""
Training curves from the runs' metrics.csv: train dashed, validation solid, one colour per run.

    uv run python scripts/tables/plot_training_curves.py models/D...-abc_full models/D...-abc_v2 --out curves.png
    uv run python scripts/tables/plot_training_curves.py models/*-v3_text models/*-v3_nohead --heads --out heads.png

Default: the distance field loss (topo) only; --heads: one panel per column of metrics.csv (every head of S1, or
the parts of the S2 loss). Validation losses of runs with different validation sets are not comparable.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TITLES = {"topo": "distance field", "all": "key points (all)", "end": "end points", "sharp": "sharp turns",
          "junc": "junctions", "usm": "under-sampled regions", "text": "text head (loss)",
          "text_iou": "text head: validation IoU", "total": "S2 total", "edge": "S2 edge flags",
          "skel": "S2 stroke cells", "valence": "S2 valence", "keypt": "S2 point positions",
          "acc_pos": "S2 stroke cells correct", "acc_neg": "S2 empty cells correct"}


def run_label(name):
    """D2026-10-12T17-15-37-abc_v2_resume -> abc_v2_resume"""
    m = re.match(r"D\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d-(.+)", name)
    return m.group(1) if m else name


def read(run: Path) -> list[dict]:
    with open(run / "metrics.csv") as f:
        return list(csv.DictReader(f))


def draw(ax, data, col):
    for i, (run, rows) in enumerate(data.items()):
        for split, style in (("train", "--"), ("val", "-")):
            pts = [(int(r["epoch"]), float(r[col])) for r in rows if r["split"] == split and r.get(col) not in (None, "")]
            if pts:
                ax.plot(*zip(*pts), style, color=f"C{i}", marker="o" if split == "val" else None, ms=3,
                        label=f"{run_label(run.name)} ({split})")


def plot_curves(data, path, loss="topo"):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    draw(ax, data, loss)
    ax.set_xlabel("epoch")
    ax.set_ylabel(f"{loss} loss")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_heads(data, path):
    """One panel per column found in the runs (columns missing in a run are skipped there)."""
    cols = []
    for rows in data.values():
        for k in (rows[0].keys() if rows else []):
            if k not in ("epoch", "split", "n") and k not in cols:
                cols.append(k)
    nc = 3
    nr = math.ceil(len(cols) / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.0 * nr), squeeze=False)
    for ax, col in zip(axes.flat, cols):
        draw(ax, data, col)
        ax.set_title(TITLES.get(col, col), fontsize=9)
        ax.set_xlabel("epoch", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(cols):]:
        ax.axis("off")
    h, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, labels, loc="lower center", ncol=min(4, len(labels)), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.04 + 0.02 * math.ceil(len(labels) / 4), 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="run folders with metrics.csv")
    ap.add_argument("--out", type=Path, required=True, help="PNG")
    ap.add_argument("--heads", action="store_true", help="every column, one panel each")
    a = ap.parse_args()
    data = {r: read(r) for r in a.runs}
    (plot_heads if a.heads else plot_curves)(data, a.out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
