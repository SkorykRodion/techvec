"""
`techvec raster CONFIG`: <split>/labels/ -> for every style variant v: png/<v>/<name>.png, ann/<v>/<name>.png
(annotation label map, drawings with annotations) and styles/<v>/<name>.json (what was drawn).

raster.labels_from: new rasters for an existing dataset. Its svg/, labels/, keypt/, gt/ are linked, not
recomputed, e.g. thicker lines or raster.scale 2 for the same drawings.
"""
from __future__ import annotations

import random
import shutil
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from techvec.config import save_config
from techvec.dataprep.config import RasterConfig, load, workers
from techvec.dataprep.style import sample_style
from techvec.dataset.layout import DatasetLayout
from techvec.dataset.schema import read_json, write_json
from techvec.render.raster import rasterize
from techvec.render.spacing import line_spacing

LINKED = ("svg", "labels", "keypt", "gt")    # parts of a dataset that do not depend on the raster
RASTER_DIRS = ("png", "ann", "styles")


def raster_drawing(labels: dict, cfg: RasterConfig, rng: random.Random):
    """Labels of one drawing -> [(variant, RGBA image, label map or None, style record)] for every variant."""
    prims = [p for p in labels["primitives"] if p.get("in_gt", p.get("visible", True))]
    w, h, ann = labels["width"], labels["height"], labels.get("annotations")
    spacing = line_spacing(prims)
    out = []
    for v, style_cfg in enumerate(cfg.variants, start=1):
        style, record = sample_style(prims, style_cfg, rng, spacing=spacing, has_text=ann is not None)
        img, label = rasterize(prims, w, h, style, ann, cfg.scale, cfg.keep_widths)
        if cfg.scale != 1.0:
            record["scale"] = cfg.scale
        out.append((v, img, label, record))
    return out


_JOB = {}


def _init(cfg, seed):
    _JOB.update(cfg=cfg, seed=seed)


def _work(job):
    root, name = job
    ds = DatasetLayout(Path(root))
    try:
        labels = read_json(ds.labels(name))
        rasters = raster_drawing(labels, _JOB["cfg"], random.Random(f"{_JOB['seed']}:{name}"))
    except Exception as e:  # one bad drawing must not stop the run
        return name, None, f"{type(e).__name__}: {e}"
    for v, img, label, record in rasters:
        img.save(ds.png(v, name))
        if label is not None:
            Image.fromarray(label).save(ds.ann(v, name))
        write_json(ds.style(v, name), record)
    return name, [r for *_, r in rasters], None


def prepare(ds: DatasetLayout, n_variants: int, source: Path | None, overwrite: bool):
    """Output folders of one split; links to the source dataset's vector part with labels_from."""
    if any((ds.root / d).exists() and any((ds.root / d).iterdir()) for d in RASTER_DIRS):
        if not overwrite:
            raise SystemExit(f"{ds.root} already has rasters: remove them or pass --overwrite")
        for d in RASTER_DIRS:
            shutil.rmtree(ds.root / d, ignore_errors=True)
    ds.root.mkdir(parents=True, exist_ok=True)
    if source is not None:
        source = source.expanduser().resolve()
        for sub in LINKED:
            link = ds.root / sub
            if (source / sub).exists() and not link.exists():
                link.symlink_to(source / sub, target_is_directory=True)
    for v in range(1, n_variants + 1):
        for d in RASTER_DIRS:
            (ds.root / d / str(v)).mkdir(parents=True, exist_ok=True)
    (ds.root / "img_index.txt").unlink(missing_ok=True)   # the training loader rebuilds its index


def main():
    cfg, args = load(__doc__, need=("splits", "raster"), overwrite=True)
    rc = cfg.raster
    jobs = []
    for split, root in cfg.splits.items():
        ds = DatasetLayout(root)
        prepare(ds, len(rc.variants), rc.labels_from[split] if rc.labels_from else None, args.overwrite)
        save_config(ds.root, cfg, name="raster_config.yaml")
        names = ds.names()
        jobs += [(str(ds.root), name) for name in (names[: rc.limit] if rc.limit else names)]
    print(f"{len(jobs)} drawings x {len(rc.variants)} variants", flush=True)
    regimes, quality, widths, capped, failed = Counter(), Counter(), [], [], []
    with Pool(workers(args), initializer=_init, initargs=(rc, cfg.seed)) as pool:
        for name, records, err in tqdm(pool.imap_unordered(_work, jobs, chunksize=4), total=len(jobs)):
            if err:
                failed.append(f"{name}\t{err}")
                continue
            for r in records:
                regimes[r["regime"]] += 1
                quality[r["quality"]] += 1
                capped.append(r["capped_frac"])
                if r["widths_median"] is not None:
                    widths.append(r["widths_median"])
    if failed:
        log = Path(next(iter(cfg.splits.values()))) / "raster_failed.txt"
        log.write_text("\n".join(failed) + "\n")
        print(f"{len(failed)} drawings failed -> {log}")
    if widths:
        print("regimes:", dict(regimes), " quality:", dict(quality))
        w10, w50, w90 = np.percentile(widths, [10, 50, 90])
        print(f"median line width, px: 10% {w10:.2f} | 50% {w50:.2f} | 90% {w90:.2f}")
        c50, c90 = 100 * np.percentile(capped, [50, 90])
        print(f"lines narrowed by the density cap: median {c50:.1f}%, 90% {c90:.1f}%")
