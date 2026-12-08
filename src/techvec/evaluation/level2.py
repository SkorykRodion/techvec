"""
Level-2 experiment: the same network output, four ways to primitives, each written as its own run.
`techvec level2 CONFIG --images DIR --exp NAME`; CONFIG: a vectorize config (configs/vectorize/primitives.yaml):
inference, fit (level 1) and level2 (the energy of a / b; null = defaults with the tolerance of fit).

    uv run techvec level2 configs/vectorize/primitives.yaml --images runs/light_v2/input --exp l2 --limit 10 \
        --set inference.udf=models/<run>/best_val_udf.pth
    uv run techvec eval geometry --gt data/abc_ds_test --runs runs/l2_l1 runs/l2_a runs/l2_b0 runs/l2_b --out runs/l2_eval.csv

    # lambda sweep (ablation: accuracy vs number of primitives); networks, l1 and b0 are computed once per image,
    # a / b once per lambda -> runs/<exp>_a_lam<lam>/, runs/<exp>_b_lam<lam>/; one process per style folder:
    uv run techvec level2 configs/vectorize/primitives.yaml --images runs/light_v2/input --exp l2sweep --limit 10 \
        --lams 1,2,4,8,16 --styles 1

  l1   level 1: NDC polylines -> stroke grouping -> hierarchical fit (techvec vectorize)
  a    l1 refined by minimising the energy on the distance field (geometry.energy.refine)
  b0   primitives straight from the field by 3 x 3 decomposition and bottom-up merging (geometry.decompose)
  b    b0 refined by the same energy

runs/<exp>_<method>/svg/<style>/<name>.svg (what `techvec eval` reads), stats/<style>.csv (primitives, energy,
moves, seconds per image) and config.yaml (the vectorize config, the energy and decomposition settings used). --images is a folder of images or of style folders (runs/<exp>/input layout).
"""
from __future__ import annotations

import csv
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from techvec.config import parse_args, save_config
from techvec.geometry.decompose import DecomposeConfig, decompose
from techvec.geometry.energy import DistanceField, EnergyConfig, merged_field, refine
from techvec.geometry.prim_graph import PrimGraph
from techvec.inference.predictor import Vectorizer
from techvec.io.image import IMAGE_EXT
from techvec.io.svg import primitives_to_svg
from techvec.pipeline import VectorizeConfig, vectorize_image

METHODS = ("l1", "a", "b0", "b")


def network_part(path, vec, fit_cfg):
    """One image -> networks, stroke grouping and level 1 (GPU): everything the CPU part needs, picklable."""
    d = vectorize_image(path, vec, fit_cfg)
    v = d.vectorization
    return {"pieces": d.pieces, "distance": v.distance, "clip": v.distance_clip, "canvas": v.canvas_size,
            "merged": d.merged,
            "px": d.px,                          # canvas units per original pixel (pipeline.ink_frame)
            "prims": d.fit_stats["prims"], "fit_s": d.timings["fit"], "timings": dict(v.timings)}


def cpu_part(n, e_cfgs, d_cfg, methods):
    """{method key: (pieces, stats)} from network_part's result.

    e_cfgs: {suffix: EnergyConfig}; a / b run once per entry, keys "a<suffix>" / "b<suffix>"."""
    field, s = DistanceField(n["distance"], n["clip"]), n["px"]
    out = {}
    fields = {False: field}                           # {merged_field: field} for the refinement of level 1
    if any(c.merged_field for c in e_cfgs.values()):
        m = n["merged"]
        fields[True] = field if not len(m.get("removed", ())) else DistanceField(
            merged_field(n["distance"], n["clip"], m["removed"], m["strokes"], s), n["clip"])
    if "l1" in methods:
        out["l1"] = (n["pieces"], {"prims": n["prims"], "seconds": n["fit_s"]})
    g_l1 = PrimGraph.from_pieces(n["pieces"])
    if "b0" in methods or "b" in methods:
        g0, st0 = decompose(field, s, d_cfg)
        if "b0" in methods:
            out["b0"] = (g0.to_pieces(), st0)
    for suffix, e_cfg in e_cfgs.items():
        if "a" in methods:
            g, st = refine(g_l1, fields[e_cfg.merged_field], e_cfg, s)
            st["seconds"] += n["fit_s"]
            out["a" + suffix] = (g.to_pieces(), st)
        if "b" in methods:
            g, st = refine(g0, field, e_cfg, s)
            st["seconds"] += st0["seconds"]
            out["b" + suffix] = (g.to_pieces(), st)
    return out


def _init_worker():
    import torch
    torch.set_num_threads(1)


def run_images(files, vec, fit_cfg, e_cfgs, d_cfg, methods, workers=0):
    """Yields (file, network part without the field, {method key: (pieces, stats)}) in the order of `files`.
    workers > 0: the CPU part runs in that many processes while the GPU goes on with the next images; at most
    2 * workers results are held (a 1024 px drawing's field is 16 MB)."""
    def head(n):
        return {k: v for k, v in n.items() if k not in ("distance", "pieces")}

    if not workers:
        for f in files:
            n = network_part(f, vec, fit_cfg)
            yield f, head(n), cpu_part(n, e_cfgs, d_cfg, methods)
        return
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init_worker) as pool:
        queue = deque()
        for f in files:
            n = network_part(f, vec, fit_cfg)
            queue.append((f, head(n), pool.submit(cpu_part, n, e_cfgs, d_cfg, methods)))
            while queue and (queue[0][2].done() or len(queue) >= 2 * workers):
                f0, h0, fu = queue.popleft()
                yield f0, h0, fu.result()
        while queue:
            f0, h0, fu = queue.popleft()
            yield f0, h0, fu.result()


def main():
    def add_arguments(ap):
        ap.add_argument("--images", type=Path, required=True, help="image folder, or folder of style folders")
        ap.add_argument("--exp", required=True, help="runs/<exp>_<method>/")
        ap.add_argument("--runs", type=Path, default=Path("runs"))
        ap.add_argument("--methods", default=",".join(METHODS))
        ap.add_argument("--limit", type=int, default=0, help="images per style folder (0 = all)")
        ap.add_argument("--lams", default=None, help="comma-separated lambdas (sweep); overrides level2.lam")
        ap.add_argument("--styles", default=None, help="comma-separated style folders to process (default: all)")
        ap.add_argument("--workers", type=int, default=0,
                        help="processes for the CPU part (0 = in this process); about 0.5 GB of RAM each. Same "
                             "results as one process with OMP_NUM_THREADS=1; more threads change the sums of the "
                             "optimiser by rounding (coordinates by hundredths of a px, rarely a primitive). The "
                             "seconds of stats/ include the load of the other processes")

    cfg, a = parse_args(VectorizeConfig, __doc__, add_arguments)
    if cfg.fit is None:
        raise SystemExit(f"{a.config}: fit is null, level 1 is needed")
    methods = [m for m in a.methods.split(",") if m]
    src = a.images
    styles = sorted(p for p in src.iterdir() if p.is_dir()) or [src]
    if a.styles:
        styles = [p for p in styles if p.name in a.styles.split(",")]
    fit_cfg = cfg.fit
    energy = cfg.level2 or EnergyConfig(tol=fit_cfg.tol)
    lams = [float(x) for x in a.lams.split(",")] if a.lams else [energy.lam]
    e_cfgs = {(f"_lam{lam:g}" if a.lams else ""): EnergyConfig.from_dict({**energy.to_dict(), "lam": lam})
              for lam in lams}
    d_cfg = DecomposeConfig(tol=fit_cfg.tol)
    vec = Vectorizer(cfg.inference)
    keys = [m for m in methods if m in ("l1", "b0")] + [m + sfx for sfx in e_cfgs for m in methods if m in ("a", "b")]
    dirs = {k: a.runs / f"{a.exp}_{k}" for k in keys}
    for k, dr in dirs.items():
        m, sfx = k[:2] if k.startswith(("l1", "b0")) else k[0], k[2:] if k.startswith(("l1", "b0")) else k[1:]
        save_config(dr, {"method": m, "images": str(src), "vectorize": cfg,
                         "energy": e_cfgs[sfx] if m in ("a", "b") else None,
                         "decompose": d_cfg if m in ("b0", "b") else None})
    rows = {k: [] for k in keys}
    for style in styles:
        brush = style.name if style != src else "1"
        files = sorted(p for p in style.iterdir() if p.suffix.lower() in IMAGE_EXT)
        files = files[:a.limit] if a.limit else files
        t0 = time.time()
        for f, n, res in run_images(files, vec, fit_cfg, e_cfgs, d_cfg, methods, a.workers):
            (h, w), s, tv = n["canvas"], n["px"], n["timings"]
            t_net = tv["total"]
            for m, (pieces, st) in res.items():
                out = dirs[m] / "svg" / brush / f"{f.stem}.svg"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(primitives_to_svg(pieces, str(w), str(h), (0.0, 0.0, float(w), float(h)), s))
                rows[m].append({"brush": brush, "name": f.stem, "networks_s": round(t_net, 3),
                                "t_networks": round(tv["networks"], 3), "t_topology": round(tv["topology"], 3),
                                "t_strokes": round(tv["strokes"], 3),
                                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()
                                   if not isinstance(v, dict)}})
            print(f"{brush}/{f.stem}: " + ", ".join(f"{k} {res[k][1]['prims']} prims {res[k][1]['seconds']:.1f} s"
                                                     for k in keys) + f" ({time.time() - t0:.1f} s)", flush=True)
            t0 = time.time()
    for k, rs in rows.items():
        cols = list(dict.fromkeys(c for r in rs for c in r))
        for brush in dict.fromkeys(r["brush"] for r in rs):
            (dirs[k] / "stats").mkdir(exist_ok=True)
            with open(dirs[k] / "stats" / f"{brush}.csv", "w", newline="") as fh:
                wr = csv.DictWriter(fh, cols)
                wr.writeheader()
                wr.writerows(r for r in rs if r["brush"] == brush)
    print("-> " + " ".join(str(d) for d in dirs.values()))
