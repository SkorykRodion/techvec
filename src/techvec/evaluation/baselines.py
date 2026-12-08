"""
Classical vectorization methods for comparison (thesis: review of existing solutions): `techvec baselines`.

  potrace   OUTLINE tracing (Potrace, the engine of Inkscape "Trace Bitmap"): binarization -> closed contours of
            the black regions -> Bezier curves.
  skeleton  classical CENTRE-LINE vectorization (the basis of most raster-to-vector programs for drawings):
            binarization -> skeleton (Zhang-Suen) -> pixel chains between nodes -> Ramer-Douglas-Peucker.

Settings: configs/baselines.yaml (a method runs when its section is not null). Output: one run per method in the
run format (runs.py, as `techvec run`), so eval and compare read it:
  <out>/<method>/input/<variant>/<name>.png   <out>/<method>/svg/<variant>/<name>.svg

  sudo apt install potrace
  uv run techvec baselines configs/baselines.yaml runs/real_v2/input/real runs --variant real --set thr=0.75
"""
from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from techvec.config import Config, check, parse_args, save_config

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class PotraceConfig(Config):
    turdsize: int = 2              # drop specks smaller than this, px


@dataclass(frozen=True)
class SkeletonConfig(Config):
    eps: float = 1.0               # RDP tolerance, px
    min_len: float = 3.0           # drop branches shorter than this, px


@dataclass(frozen=True)
class BaselinesConfig(Config):
    thr: float = 0.45              # ink = darker than thr x 255 (Inkscape "Brightness cutoff")
    resize_to: int = 0             # long side at most this, INTER_AREA as Vectorizer.load_image (0 = keep)
    potrace: PotraceConfig | None = PotraceConfig()
    skeleton: SkeletonConfig | None = SkeletonConfig()

    def __post_init__(self):
        check(0 < self.thr < 1 and self.resize_to >= 0, "thr must be within 0..1, resize_to >= 0")

    def methods(self) -> list[str]:
        return [m for m in ("potrace", "skeleton") if getattr(self, m) is not None]


def load_gray(path):
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im.convert("RGB"), mask=im.getchannel("A"))
        im = bg
    return np.asarray(im.convert("L"))


def shrink(g, side):
    """As Vectorizer.load_image: long side down to `side`, INTER_AREA (only down-scaling)."""
    h, w = g.shape
    if not side or max(h, w) <= side:
        return g
    import cv2
    r = side / max(h, w)
    return cv2.resize(g, (int(w * r), int(h * r)), interpolation=cv2.INTER_AREA)


def binarize(g, thr):
    """Ink = True. thr: share of the brightness, as "Brightness cutoff" in Inkscape (0.45 by default)."""
    return g < thr * 255


def run_potrace(ink, out_svg, turdsize):
    h, w = ink.shape
    pbm = out_svg.with_suffix(".pbm")
    Image.fromarray(np.where(ink, 0, 255).astype(np.uint8)).convert("1").save(pbm)
    # -s: SVG; page size = raster size (1 pt = 1 px), coordinates to 0.1 px
    subprocess.run(["potrace", "-s", "-t", str(turdsize), "-W", f"{w}pt", "-H", f"{h}pt",
                    "-o", str(out_svg), str(pbm)], check=True, capture_output=True)
    pbm.unlink(missing_ok=True)


def rdp(P, eps):
    if len(P) < 3:
        return P
    a, b = P[0], P[-1]
    ab = b - a
    L = np.hypot(*ab)
    if L < 1e-9:
        d = np.hypot(*(P - a).T)
    else:
        d = np.abs(ab[0] * (P[:, 1] - a[1]) - ab[1] * (P[:, 0] - a[0])) / L
    i = int(np.argmax(d))
    if d[i] > eps:
        return np.vstack([rdp(P[: i + 1], eps)[:-1], rdp(P[i:], eps)])
    return np.array([a, b])


def skeleton_paths(ink, min_len):
    """Skeleton -> pixel chains between nodes (ends / branchings) and closed cycles."""
    from skimage.morphology import skeletonize
    sk = skeletonize(ink)
    H, W = sk.shape
    ys, xs = np.nonzero(sk)
    on = set(zip(ys.tolist(), xs.tolist()))
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def neigh(p):
        return [(p[0] + dy, p[1] + dx) for dy, dx in nb if (p[0] + dy, p[1] + dx) in on]

    deg = {p: len(neigh(p)) for p in on}
    nodes = {p for p, d in deg.items() if d != 2}
    used = set()                      # used edges (pixel pairs)
    paths = []

    def walk(start, nxt):
        chain = [start, nxt]
        used.add(frozenset((start, nxt)))
        prev, cur = start, nxt
        while cur not in nodes:
            cand = [q for q in neigh(cur) if q != prev and frozenset((cur, q)) not in used]
            if not cand:
                break
            prev, cur = cur, cand[0]
            used.add(frozenset((prev, cur)))
            chain.append(cur)
            if cur == start:
                break
        return chain

    for p in nodes:
        for q in neigh(p):
            if frozenset((p, q)) not in used:
                paths.append(walk(p, q))
    for p in on:                      # cycles without nodes (e.g. circles)
        for q in neigh(p):
            if frozenset((p, q)) not in used:
                paths.append(walk(p, q))
    out = []
    for c in paths:
        P = np.array([(x, y) for y, x in c], float)
        if len(P) >= 2 and np.hypot(*np.diff(P, axis=0).T).sum() >= min_len:
            out.append(P)
    return out


def run_skeleton(ink, out_svg, eps, min_len):
    h, w = ink.shape
    polys = [rdp(P, eps) for P in skeleton_paths(ink, min_len)]
    body = "\n".join('<path d="M ' + " L ".join(f"{x:.1f} {y:.1f}" for x, y in P) + '"/>' for P in polys)
    out_svg.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
                       f'<g fill="none" stroke="black" stroke-width="1">\n{body}\n</g>\n</svg>\n')


def main():
    def add_arguments(ap):
        ap.add_argument("images", type=Path, help="folder of rasters (e.g. runs/real_v2/input/real)")
        ap.add_argument("out", type=Path, help="parent folder of the runs: <out>/<method>/")
        ap.add_argument("--variant", default="real", help="raster variant (folder name inside input/ and svg/)")

    cfg, a = parse_args(BaselinesConfig, __doc__, add_arguments)
    files = sorted(f for f in a.images.iterdir() if f.suffix.lower() in IMG_EXT)
    if cfg.potrace is not None and shutil.which("potrace") is None:
        raise SystemExit("potrace not found: sudo apt install potrace")
    for m in cfg.methods():
        run = a.out / m
        (run / "svg" / a.variant).mkdir(parents=True, exist_ok=True)
        (run / "input" / a.variant).mkdir(parents=True, exist_ok=True)
        save_config(run, cfg)
        t_all = time.time()
        for f in files:
            gray = shrink(load_gray(f), cfg.resize_to)
            ink = binarize(gray, cfg.thr)
            dst = run / "svg" / a.variant / f"{f.stem}.svg"
            inp = run / "input" / a.variant / f"{f.stem}.png"
            if not inp.exists():
                Image.fromarray(gray).save(inp)
            t = time.time()
            try:
                if m == "potrace":
                    run_potrace(ink, dst, cfg.potrace.turdsize)
                else:
                    run_skeleton(ink, dst, cfg.skeleton.eps, cfg.skeleton.min_len)
                print(f"[{m}] {f.name}: {time.time() - t:.2f} s")
            except Exception as e:  # noqa: BLE001  one bad image must not stop the run
                print(f"[{m}] {f.name}: ERROR {type(e).__name__}: {e}")
        print(f"[{m}] {len(files)} images in {time.time() - t_all:.1f} s -> {run / 'svg' / a.variant}")
