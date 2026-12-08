"""
`techvec fit CONFIG SOURCE OUT`: primitives for every SVG of a run, in parallel, with the fit section of a
vectorize config (the algorithm is geometry/fit.py):

    SOURCE/svg/<v>/<name>.svg     polylines of the networks or of any other method
    SOURCE/input/<v>/<name>.png   the input raster (ink, for merging double contours)
    OUT/svg/<v>/<name>.svg        primitives (M / L / A / C paths), DXF next to them with outputs.dxf
    OUT/fit_stats.csv             per drawing: strokes, primitives by type, seconds

    uv run techvec fit configs/vectorize/primitives.yaml runs/light_ft runs/light_ft_prim

Tolerances are in px of the input raster (the viewBox scale of the SVG is taken into account).
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import numpy as np

from techvec.geometry.fit import FitConfig, fit_polylines, ink_mask
from techvec.io.dxf import primitives_to_dxf
from techvec.io.svg import primitives_to_svg, read_polylines, svg_frame

_LIMITED = False   # per worker process: the memory limit is set once


def _apply_mem_limit(mem_gb):
    """Memory limit of a worker (RLIMIT_DATA): a blow-up on one drawing is a MemoryError there, not an OOM of WSL."""
    global _LIMITED
    if _LIMITED or not mem_gb:
        return
    import resource
    base = 0
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmData:"):
                base = int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_DATA, (base + int(mem_gb * 1024 ** 3), resource.RLIM_INFINITY))
    except (ValueError, OSError):
        pass
    _LIMITED = True


def process_job(job, cfg: FitConfig, mem_gb: float, dxf: dict | None):
    _apply_mem_limit(mem_gb)
    return fit_svg_file(*job, cfg, dxf=dxf)


def fit_svg_file(src_svg, dst_svg, png, cfg: FitConfig, dxf=None):
    """One SVG (+ its input raster for the ink mask) -> primitives SVG (+ DXF next to it if dxf = dict(scale,
    bezier)). Returns a stats row."""
    t0 = time.time()
    try:
        width, height, (x0, y0, vw, vh) = svg_frame(src_svg)
        ink, img_w = None, None
        if png and os.path.exists(png):
            from PIL import Image
            im = Image.open(png)
            img_w = im.size[0]
            ink = ink_mask(im, cfg.ink_thr)
        s = vw / img_w if img_w else 1.0               # viewBox units per input pixel
        polys = read_polylines(src_svg, cfg.step * s)
        pieces, stats = fit_polylines(polys, ink, (x0, y0, s), cfg)
        Path(dst_svg).parent.mkdir(parents=True, exist_ok=True)
        Path(dst_svg).write_text(primitives_to_svg(pieces, width, height, (x0, y0, vw, vh), s))
        if dxf is not None:
            primitives_to_dxf(pieces, y0 + vh, str(Path(dst_svg).with_suffix(".dxf")), **dxf)
        return {"name": Path(src_svg).stem, **stats, "sec": round(time.time() - t0, 2), "error": ""}
    except Exception as e:
        import traceback
        return {"name": Path(src_svg).stem, "error": f"{type(e).__name__}: {e} | "
                + traceback.format_exc(limit=2).strip().splitlines()[-1]}


def main():
    from concurrent.futures import TimeoutError as FutureTimeout
    from concurrent.futures import as_completed

    from pebble import ProcessPool
    from tqdm import tqdm

    from techvec.config import parse_args, save_config
    from techvec.pipeline import VectorizeConfig
    from techvec.runs import RunLayout

    def add_arguments(ap):
        ap.add_argument("source", type=Path, help="run with polylines: runs/<exp> (svg/<v>/, input/<v>/)")
        ap.add_argument("out", type=Path, help="run to write: runs/<exp>_prim")
        ap.add_argument("--variants", default="", help="comma-separated (default: all folders of svg/)")
        ap.add_argument("--limit", type=int, default=0, help="first N drawings of each variant (0 = all)")
        ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
        ap.add_argument("--timeout", type=float, default=300, help="seconds per drawing")
        ap.add_argument("--mem_gb", type=float, default=2.0, help="memory limit per worker, GB (0 = none)")

    cfg, a = parse_args(VectorizeConfig, __doc__, add_arguments)
    if cfg.fit is None:
        raise SystemExit(f"{a.config}: fit is null, nothing to fit")
    src, dst = RunLayout(a.source), RunLayout(a.out)
    variants = a.variants.split(",") if a.variants else src.variants()
    dxf = dict(scale=cfg.outputs.dxf_scale, bezier=cfg.outputs.dxf_bezier) if cfg.outputs.dxf else None
    jobs = []
    for v in variants:
        files = sorted(src.svg(v).glob("*.svg"))
        if a.limit:
            files = files[: a.limit]
        for f in files:
            png = src.input(v) / f"{f.stem}.png"
            jobs.append((str(f), str(dst.svg(v) / f.name), str(png) if png.exists() else ""))
        if src.input(v).exists() and not dst.input(v).exists():      # eval and compare read the inputs
            shutil.copytree(src.input(v), dst.input(v))
    dst.root.mkdir(parents=True, exist_ok=True)
    save_config(dst.root, cfg)
    print(f"{len(jobs)} SVG -> {dst.root / 'svg'}", flush=True)
    rows = []
    with ProcessPool(max_workers=a.workers, max_tasks=20) as pool:
        futs = {pool.schedule(process_job, args=(j, cfg.fit, a.mem_gb, dxf), timeout=a.timeout): j for j in jobs}
        for fu in tqdm(as_completed(futs), total=len(futs)):
            name = Path(futs[fu][0]).stem
            try:
                rows.append(fu.result())
            except FutureTimeout:
                rows.append({"name": name, "error": f"timeout >{a.timeout:.0f}s"})
            except MemoryError:
                rows.append({"name": name, "error": f"out of memory (>{a.mem_gb} GB)"})
            except Exception as e:  # noqa: BLE001  a crashed worker too
                rows.append({"name": name, "error": f"{type(e).__name__}: {e}"})
    errs = [r for r in rows if r.get("error")]
    ok = [r for r in rows if not r.get("error")]
    cols = ["name", "in_paths", "in_segs", "strokes", "double_merged", "paths", "prims",
            "lines", "arcs", "cubics", "circles", "snapped", "sec"]
    with open(dst.root / "fit_stats.csv", "w") as f:
        f.write(",".join(cols) + "\n")
        for r in ok:
            f.write(",".join(f'"{r[c]}"' if c == "name" else str(r[c]) for c in cols) + "\n")
    if errs:
        (dst.root / "fit_failed.txt").write_text("\n".join(f"{r['name']}\t{r['error']}" for r in errs) + "\n")
        print(f"{len(errs)} failed -> {dst.root / 'fit_failed.txt'}")
    if ok:
        tot = {c: sum(r[c] for r in ok) for c in cols[1:-1]}
        print(f"{tot['in_segs']} input segments -> {tot['prims']} primitives "
              f"({tot['in_segs'] / max(tot['prims'], 1):.1f}x fewer): lines {tot['lines']}, arcs {tot['arcs']}, "
              f"circles {tot['circles']}, Bezier {tot['cubics']}; double contours merged {tot['double_merged']}; "
              f"{np.mean([r['sec'] for r in ok]):.2f} s per drawing")
