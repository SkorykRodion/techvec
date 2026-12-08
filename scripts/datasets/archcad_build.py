"""Fragments of ArchCAD (data/archcad, gated, CC BY-NC 4.0, evaluation only) -> a test set with ground truth.

    uv run python scripts/datasets/archcad_build.py     # data/archcad_clean, data/archcad_thick (CPU, reads the zips)

Fragments: scripts/datasets/archcad_check/test_ids.json (150, fixed before any run by archcad_check/select.py), 980 x 980 px.
  <out>/png/1/<id>.png     raster 1000 x 1000: PAD px of white on each side (980 is not a multiple of 8, so the networks
                           would lose the last 4 px)
  <out>/svg/<id>.svg       ground truth, px of the raster
  <out>/labels/<id>.json   primitives (line / arc / circle / ellipse), for seg_ratio and --detail
  <out>/overlay/<id>.png   ground truth over the raster (first OVERLAYS ids), clean only
  clean: the png of the dataset (lines 1 px).  thick: the ground truth drawn by render.raster.rasterize (regimes of
  line width of dataset v2, limited by the spacing between lines, scan quality), seeded per id.

Ground truth: the SVG of the dataset (path M L / M A, circle, ellipse with rotation) cut to the fragment; pieces under
MIN_LEN px dropped; primitives lying on others (dataprep.dedupe: 95 % of the length within 0.5 px) dropped; collinear
lines that overlap become one line (lines that only touch stay apart). Dashes: solid, as drawn by the dataset.
"""
import argparse
import io
import json
import math
import random
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from svgpathtools import Arc, Line, parse_path

from techvec.dataprep.dedupe import find_duplicates
from techvec.dataprep.style import ScanConfig, StyleConfig, sample_style
from techvec.render.raster import rasterize

ROOT = Path(__file__).resolve().parents[2]
SIDE, PAD, MIN_LEN, OVERLAYS = 980, 10, 1.0, 20
STEP = 0.5


def clip_line(a, b):
    """Part of a segment inside the fragment (Liang-Barsky) or None."""
    d, t0, t1 = b - a, 0.0, 1.0
    for k in (0, 1):
        for p, q in ((-d[k], a[k]), (d[k], SIDE - a[k])):
            if abs(p) < 1e-12:
                if q < 0:
                    return None
            elif p < 0:
                t0 = max(t0, q / p)
            else:
                t1 = min(t1, q / p)
    return None if t0 >= t1 else np.array([a + t0 * d, a + t1 * d])


def clip_curve(P, closed):
    """Runs of a sampled curve inside the fragment; a closed one that is cut starts outside."""
    ok = ((P >= 0) & (P <= SIDE)).all(1)
    if ok.all():
        return [P], closed
    if closed and ok.any():
        k = int(np.flatnonzero(~ok)[0])
        P, ok = np.roll(P[:-1], -k, 0), np.roll(ok[:-1], -k)
        P, ok = np.concatenate([P, P[:1]]), np.append(ok, ok[0])
    lab, n = ndimage.label(ok)
    return [P[lab == i] for i in range(1, n + 1) if (lab == i).sum() > 1], False


def ellipse(cx, cy, rx, ry, deg):
    n = max(24, int(2 * math.pi * max(rx, ry) / STEP))
    t = np.linspace(0, 2 * math.pi, n + 1)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    x, y = rx * np.cos(t), ry * np.sin(t)
    return np.stack([cx + c * x - s * y, cy + s * x + c * y], 1)


def read(svg):
    """[{type, pts}] in px of the fragment, cut to it."""
    out, other = [], set()
    for e in ET.fromstring(svg).iter():
        t = e.tag.split("}")[-1]
        if t == "path":
            for seg in parse_path(e.get("d")):
                if isinstance(seg, Line):
                    q = clip_line(*(np.array([z.real, z.imag]) for z in (seg.start, seg.end)))
                    if q is not None:
                        out.append({"type": "line", "pts": q})
                elif isinstance(seg, Arc):
                    L = abs(seg.radius.real * math.radians(seg.delta)) if abs(seg.radius.real - seg.radius.imag) < 1e-6 \
                        else seg.length(error=1e-3)
                    z = np.array([seg.point(u) for u in np.linspace(0, 1, max(8, int(L / STEP) + 1))])
                    for q in clip_curve(np.stack([z.real, z.imag], 1), False)[0]:
                        out.append({"type": "arc", "pts": q})
                else:
                    other.add(type(seg).__name__)
        elif t in ("circle", "ellipse"):
            g = lambda k: float(e.get(k))
            m = re.match(r"rotate\(([-\d.e]+)[ ,]+([-\d.e]+)[ ,]+([-\d.e]+)\)$", e.get("transform") or "")
            if e.get("transform") and not (m and abs(float(m[2]) - g("cx")) < 1e-3 and abs(float(m[3]) - g("cy")) < 1e-3):
                other.add(e.get("transform"))
            r = (g("r"), g("r")) if t == "circle" else (g("rx"), g("ry"))
            runs, whole = clip_curve(ellipse(g("cx"), g("cy"), *r, float(m[1]) if m else 0.0), True)
            out += [{"type": t if whole else "arc" if t == "circle" else "curve", "pts": q} for q in runs]
        elif t not in ("svg", "g"):
            other.add(t)
    if other:
        raise ValueError(f"not handled: {other}")
    return out


def length(P):
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


def union_lines(prims, off=0.5, ang=0.5, over=0.5):
    """Collinear lines (both ends of the shorter within `off` px of the longer's line, `ang` degrees) that overlap by
    more than `over` px -> one line."""
    L = sorted((p["pts"] for p in prims if p["type"] == "line"), key=length, reverse=True)
    n0, changed = len(L), True
    while changed:
        changed, out = False, []
        for q in L:                                             # longest first
            for k, p in enumerate(out):
                u = p[1] - p[0]
                lu = np.linalg.norm(u)
                u = u / lu
                w = q - p[0]
                t = w @ u
                h = np.abs(w[:, 0] * u[1] - w[:, 1] * u[0])
                if h.max() > off or max(0.0, min(t.max(), lu) - max(t.min(), 0.0)) <= over:
                    continue
                v = q[1] - q[0]
                if abs(v[0] * u[1] - v[1] * u[0]) > math.sin(math.radians(ang)) * np.linalg.norm(v) and length(q) > 10:
                    continue
                a, b = min(0.0, t.min()), max(lu, t.max())
                out[k] = np.array([p[0] + a * u, p[0] + b * u])
                changed |= a < 0 or b > lu
                break
            else:
                out.append(q)
        L = sorted(out, key=length, reverse=True)
    return [p for p in prims if p["type"] != "line"] + [{"type": "line", "pts": p} for p in L], n0 - len(L)


def dedup(prims):
    d = find_duplicates([p["pts"] for p in prims])
    return [p for p, x in zip(prims, d) if not x], int(d.sum())


def ground_truth(svg):
    raw = read(svg)
    prims = [p for p in raw if length(p["pts"]) >= MIN_LEN]
    short = len(raw) - len(prims)
    prims, d1 = dedup(prims)
    prims, u = union_lines(prims)
    prims, d2 = dedup(prims)
    for p in prims:
        p["pts"] = p["pts"] + PAD
    return prims, {"raw": len(raw), "short": short, "dup": d1 + d2, "union": u, "prims": len(prims)}


def dense(P):
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    u = np.arange(0, d[-1] + 0.25, 0.5)
    return np.stack([np.interp(u, d, P[:, 0]), np.interp(u, d, P[:, 1])], 1)


def write(out, name, img, prims, W):
    for d in ("png/1", "svg", "labels"):
        (out / d).mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out / f"png/1/{name}.png")
    body = "\n".join('<path d="M ' + " L ".join(f"{x:.3f} {y:.3f}" for x, y in p["pts"]) + '"/>' for p in prims)
    (out / f"svg/{name}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{W}" viewBox="0 0 {W} {W}">\n'
        f'<g fill="none" stroke="black" stroke-width="1">\n{body}\n</g>\n</svg>\n')
    (out / f"labels/{name}.json").write_text(json.dumps({"name": name, "width": W, "height": W, "primitives": [
        {"type": p["type"], "in_gt": True, "visible": True, "pts": np.round(p["pts"], 3).tolist()} for p in prims]}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(ROOT / "data/archcad"), help="svg.zip and png.zip of the dataset")
    ap.add_argument("--ids", default=str(Path(__file__).parent / "archcad_check/test_ids.json"))
    ap.add_argument("--out", default=str(ROOT / "data/archcad_"), help="prefix of the output folders (+ clean / thick)")
    ap.add_argument("--limit", type=int, default=0, help="only the first n ids (0 = all)")
    a = ap.parse_args()
    ids = json.load(open(a.ids))
    ids = ids[:a.limit] if a.limit else ids
    zs, zp = (zipfile.ZipFile(f"{a.src}/{k}.zip") for k in ("svg", "png"))
    W = SIDE + 2 * PAD
    stats = []
    for n, name in enumerate(ids):
        prims, st = ground_truth(zs.read(f"svg/{name}.svg"))
        png = Image.open(io.BytesIO(zp.read(f"png/{name}.png"))).convert("L")
        if png.size != (SIDE, SIDE):
            raise ValueError(f"{name}: {png.size}")
        clean = Image.new("L", (W, W), 255)
        clean.paste(png, (PAD, PAD))
        write(Path(a.out + "clean"), name, clean, prims, W)
        rng = random.Random(f"archcad:{name}")
        rp = [{"pts": p["pts"].tolist(), "visible": True} for p in prims]
        style, meta = sample_style(rp, StyleConfig(scan=ScanConfig(p=1.0)), rng)
        img, _ = rasterize(rp, W, W, style)
        info = meta["lines"]
        thick = Image.new("RGB", (W, W), "white")
        thick.paste(img.convert("RGB"), mask=img.split()[3])
        write(Path(a.out + "thick"), name, thick, prims, W)
        cov = np.zeros((W, W), bool)
        for p in prims:
            ij = np.clip(dense(p["pts"]).astype(int), 0, W - 1)
            cov[ij[:, 1], ij[:, 0]] = True
        ink = np.asarray(clean) < 128
        near = ndimage.distance_transform_edt(~cov) <= 1.5
        near_ink = ndimage.distance_transform_edt(~(np.asarray(clean) < 250)) <= 1.5
        st.update(name=name, regime=meta["regime"], width=float(np.median([i["width"] for i in info])),
                  ink_explained=round(float((ink & near).sum() / max(ink.sum(), 1)), 5),
                  gt_on_ink=round(float((cov & near_ink).sum() / max(cov.sum(), 1)), 5),
                  **{k: sum(p["type"] == k for p in prims) for k in ("line", "arc", "circle", "ellipse", "curve")})
        stats.append(st)
        print(st, flush=True)
        if n < OVERLAYS:
            z = 2
            ov = Image.blend(clean.convert("RGB"), Image.new("RGB", (W, W), "white"), 0.5).resize((W * z, W * z))
            d = ImageDraw.Draw(ov)
            for p in prims:
                c = {"line": (220, 0, 0), "arc": (0, 140, 0), "circle": (0, 60, 220)}.get(p["type"], (170, 0, 200))
                d.line([tuple(q * z) for q in p["pts"]], width=1, fill=c)
                for q in (p["pts"][0], p["pts"][-1]):
                    d.rectangle([*(q * z - 2), *(q * z + 2)], fill=(0, 0, 0))
            (Path(a.out + "clean") / "overlay").mkdir(exist_ok=True)
            ov.save(Path(a.out + "clean") / f"overlay/{name}.png")
    json.dump(stats, open(Path(a.out + "clean") / "stats.json", "w"), indent=0)
    for k in ("raw", "short", "dup", "union", "prims", "line", "arc", "circle", "ellipse", "curve", "width",
              "ink_explained", "gt_on_ink"):
        v = [s[k] for s in stats]
        print(f"{k}: sum {sum(v):.1f}, min / median / max {min(v):.4g} / {np.median(v):.4g} / {max(v):.4g}")


if __name__ == "__main__":
    main()
