"""
`techvec compare`: side-by-side panels of runs on images without labels (real drawings).

One picture per image:  input | run 1 | run 2 | ...
  * every SVG path in its own colour (shows how lines were grouped into strokes);
  * dots: nodes (segment ends); the fewer on straight lines and arcs, the more compact;
  * a faint copy of the input under the result, to see shifts and gaps;
  * in the title: paths / segments / nodes.
Panel titles are in Ukrainian: the panels are figures of the thesis. Counts per image and run -> <out>/stats.csv.

  uv run techvec compare --runs runs/real_base runs/real_ft --out runs/real_compare
  uv run techvec compare --runs runs/real_base runs/real_ft --zoom 0.3,0.3,0.6,0.6   # an enlarged fragment
"""

from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont
from pathlib import Path
import argparse
import csv
import colorsys
import numpy as np

from techvec.evaluation.svg_sample import canvas_size, count_nodes, load_paths


def font(size):
    for f in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def colors(n, seed=0):
    rng = np.random.default_rng(seed)
    hues = rng.permutation(n) / max(n, 1)
    return [tuple(int(255 * c) for c in colorsys.hsv_to_rgb(h, 0.85, 0.8)) for h in hues]


def seg_points(seg):
    if type(seg).__name__ == "Line":
        z = np.array([seg.start, seg.end])
    else:
        n = max(24, int(seg.length(error=1e-3) / 2))     # about a point per 2 units: large arcs must not look like polygons
        z = np.array([seg.point(t) for t in np.linspace(0, 1, n)])
    return np.stack([z.real, z.imag], 1)


def render(svg, size, bg, scale_px, line_w, dot_r):
    """SVG -> RGB of `size` (width, height of the input) over the faint input."""
    W, H = size
    canvas = Image.blend(Image.new("RGB", size, "white"), bg.convert("RGB"), 0.18)
    if svg is None or not svg.exists():
        d = ImageDraw.Draw(canvas)
        d.text((10, 10), "немає SVG", fill=(200, 0, 0), font=font(int(24 * scale_px)))
        return canvas, None
    paths = load_paths(svg)
    (x0, y0, vw, vh), _ = canvas_size(svg)
    sx, sy = W / vw, H / vh
    d = ImageDraw.Draw(canvas)
    nodes = []
    for p, col in zip(paths, colors(len(paths))):
        for seg in p:
            pts = seg_points(seg)
            pts = np.stack([(pts[:, 0] - x0) * sx, (pts[:, 1] - y0) * sy], 1)
            d.line([tuple(q) for q in pts], fill=col, width=line_w)
            nodes.append(pts[0])
            nodes.append(pts[-1])
    for x, y in nodes:
        d.ellipse([x - dot_r, y - dot_r, x + dot_r, y + dot_r], fill=(0, 0, 0))
    stats = (len(paths), sum(len(p) for p in paths), count_nodes(paths))
    return canvas, stats


def crop(im, zoom):
    if not zoom:
        return im
    W, H = im.size
    x0, y0, x1, y1 = zoom
    return im.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run folders runs/<exp> (with input/<style>/ and svg/<style>/); runs/<exp>=title")
    ap.add_argument("--brush", default="real")
    ap.add_argument("--names", nargs="*", default=None, help="only these images (names without extension)")
    ap.add_argument("--out", default="runs/real_compare")
    ap.add_argument("--zoom", default="", help="fragment x0,y0,x1,y1 as fractions (0..1), e.g. 0.25,0.25,0.6,0.6")
    ap.add_argument("--panel", type=int, default=900, help="long side of one panel, px")
    ap.add_argument("--line", type=float, default=2, help="line width, px (for a 900 px panel)")
    a = ap.parse_args()

    runs = [Path(r.split("=", 1)[0]) for r in a.runs]
    labels = {Path(r.split("=", 1)[0]): r.split("=", 1)[1] for r in a.runs if "=" in r}
    zoom = [float(v) for v in a.zoom.split(",")] if a.zoom else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in (runs[0] / "input" / a.brush).glob("*.png"))
    if a.names:
        names = [n for n in names if n in a.names]
    if not names:
        raise SystemExit(f"no inputs in {runs[0] / 'input' / a.brush}")
    rows = []
    for name in names:
        src = Image.open(runs[0] / "input" / a.brush / f"{name}.png")
        if src.mode in ("RGBA", "LA"):  # lines in the alpha channel -> on white
            white = Image.new("RGB", src.size, "white")
            white.paste(src.convert("RGB"), mask=src.getchannel("A"))
            src = white
        src = src.convert("RGB")
        W, H = src.size
        # drawn enlarged, so that lines and dots stay thin after the crop
        zf = 1.0 / min(zoom[2] - zoom[0], zoom[3] - zoom[1]) if zoom else 1.0
        k = a.panel * zf / max(W, H)
        size = (int(W * k), int(H * k))
        bg = src.resize(size, Image.LANCZOS)
        lw = max(1, round(a.line * a.panel / 900))  # width in px of the final panel (the crop is not scaled)
        dot = lw + 1
        panels = [("вхід", crop(bg, zoom))]
        for r in runs:
            im, st = render(r / "svg" / a.brush / f"{name}.svg", size, bg, k, lw, dot)
            lab = labels.get(r, r.name)
            title = lab if st is None else f"{lab}: шляхів {st[0]}, сегм. {st[1]}, вузлів {st[2]}"
            panels.append((title, crop(im, zoom)))
            rows.append((name, r.name) + (st or (0, 0, 0)))
        pw, ph = panels[0][1].size
        f = font(max(14, pw // 45))
        th = int(f.size * 1.8)
        sheet = Image.new("RGB", (pw * len(panels) + 10 * (len(panels) - 1), ph + th), "white")
        d = ImageDraw.Draw(sheet)
        for i, (t, im) in enumerate(panels):
            x = i * (pw + 10)
            sheet.paste(im, (x, th))
            d.rectangle([x, th, x + pw - 1, th + ph - 1], outline=(180, 180, 180))
            d.text((x + 6, th * 0.2), t, fill=(0, 0, 0), font=f)
        dst = out / (f"{name}_zoom.png" if zoom else f"{name}.png")
        sheet.save(dst)
        print(dst)
    with open(out / "stats.csv", "w") as fcsv:
        w = csv.writer(fcsv)                             # a drawing name may contain a comma
        w.writerow(["name", "exp", "paths", "segs", "nodes"])
        w.writerows(rows)
    print(f"-> {out}/ (one picture per image) and {out / 'stats.csv'}")
