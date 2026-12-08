"""Figure of the merged_field ablation (fig:thick-otwor): otwor (Wikimedia, CC0; lines of 8-10 px, not in the tables).
Level 1 | level 2 A | level 2 A + merged_field over the input (grey), around the circle; clean and scan. -> report_assets/thick_lines/otwor.png

    CUDA_VISIBLE_DEVICES="" uv run python scripts/tables/thick_lines_figure.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from techvec.evaluation.svg_sample import load_paths, sample_points, to_gt_frame

OUT = Path("report_assets/thick_lines/otwor.png")
ROWS = (("clean", "чистий растр"), ("scan", "імітація скану"))
COLS = (("sg_{k}_v2_prim", "рівень 1"), ("tk_otwor_{k}_a", "рівень 2 A"),
        ("tk_otwor_{k}_amf", "рівень 2 A з полем злитих контурів"))


def load(p):
    im = Image.open(p).convert("RGBA")
    return np.asarray(Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("L"))


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(2, 3, figsize=(12, 8.2))
    for r, (k, label) in enumerate(ROWS):
        gt = f"data/svg_gt_{k}/svg/otwor.svg"
        im = load(f"data/svg_gt_{k}/png/1/otwor.png")
        ax[r, 0].set_ylabel(label, fontsize=12)
        circ = np.concatenate([q["pts"] for q in json.loads(Path(f"data/svg_gt_{k}/labels/otwor.json").read_text())
                               ["primitives"] if q["type"] != "line"])
        box = (circ[:, 0].min() - 15, circ[:, 0].max() + 15, circ[:, 1].max() + 15, circ[:, 1].min() - 15)
        for c, (run, _) in enumerate(COLS):
            svg = f"runs/{run.format(k=k)}/svg/1/otwor.svg"
            ax[r, c].imshow(255 - (255 - im.astype(float)) * 0.3, cmap="gray", vmin=0, vmax=255)
            for p in load_paths(svg):
                for s in p:
                    q = to_gt_frame(sample_points([[s]], 1.0), svg, gt)
                    ax[r, c].plot(q[:, 0], q[:, 1], color="#c0392b", lw=0.8)
                    ax[r, c].plot(q[[0, -1], 0], q[[0, -1], 1], ".", color="#1f4e9e", ms=4)
        for a in ax[r]:
            a.set_xlim(box[0], box[1])
            a.set_ylim(box[2], box[3])
            a.set_xticks([])
            a.set_yticks([])
    for c, t in enumerate([t for _, t in COLS]):
        ax[0, c].set_title(t, fontsize=12)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=170)
    print(OUT)


if __name__ == "__main__":
    main()
