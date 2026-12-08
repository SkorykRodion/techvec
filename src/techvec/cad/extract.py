"""
`techvec cad CONFIG`: ABC STEP models -> <views_dir>/<id>_<view>.json, all edges of every view in model units
(dataset.schema.ViewRecord). Nothing about the drawing is decided here; filters are in CadConfig.

Every processed model gets a line in <views_dir>/cad_log.jsonl and is not processed again: an interrupted run
continues.
"""
from __future__ import annotations

import json
import traceback
from collections import Counter
from concurrent.futures import TimeoutError as FutureTimeout
from concurrent.futures import as_completed
from pathlib import Path

from pebble import ProcessPool
from tqdm import tqdm

from techvec.cad.projection import bbox, count_faces, read_step, silence_occt, view_edges
from techvec.config import save_config
from techvec.dataprep.config import CadConfig, load, workers
from techvec.dataset.layout import ViewsLayout, drawing_name
from techvec.dataset.schema import write_json


def project_model(step_path: str, cfg: CadConfig) -> tuple[list[dict], str | None]:
    """One STEP file -> (view records, reason the model was skipped or None)."""
    silence_occt()
    model_id = Path(step_path).parent.name
    if Path(step_path).stat().st_size > int(cfg.max_mb * 1e6):
        return [], "file too large"
    shape = read_step(step_path)
    if shape is None:
        return [], "read failed"
    n_faces = count_faces(shape)
    if not cfg.faces[0] <= n_faces <= cfg.faces[1]:
        return [], f"faces={n_faces}"
    x0, y0, z0, x1, y1, z1 = bbox(shape)
    dims = sorted([x1 - x0, y1 - y0, z1 - z0])
    if dims[2] <= 0 or dims[0] / dims[2] < 0.02 and dims[1] / dims[2] < 0.02:
        return [], "degenerate bbox"
    center = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
    deflection = dims[2] * 1e-3                      # curve sampling tolerance: 0.1 % of the model size
    views = []
    for view in cfg.projections:
        prims = view_edges(shape, view, center, deflection)
        n_visible = sum(p["visible"] for p in prims)
        if cfg.edges[0] <= n_visible <= cfg.edges[1]:
            views.append({"id": model_id, "view": view, "source": Path(step_path).name, "primitives": prims})
    return views, None if views else "no valid views"


def process(step_path: str, cfg: CadConfig, out: str) -> dict:
    """Worker: project one model and write its views. Returns its log record."""
    model_id = Path(step_path).parent.name
    try:
        views, skip = project_model(step_path, cfg)
    except Exception as e:  # one bad model must not stop the run
        traceback.print_exc()
        return {"id": model_id, "views": 0, "skip": f"error: {type(e).__name__}: {e}"}
    layout = ViewsLayout(Path(out))
    for v in views:
        write_json(layout.view(drawing_name(v["id"], v["view"])), v)
    return {"id": model_id, "views": len(views), "skip": skip}


def main():
    cfg, args = load(__doc__, need=("views_dir", "cad"))
    layout = ViewsLayout(cfg.views_dir)
    layout.root.mkdir(parents=True, exist_ok=True)
    save_config(layout.root, cfg, name="cad_config.yaml")
    log_path = layout.root / "cad_log.jsonl"
    done = {json.loads(line)["id"] for line in log_path.read_text().splitlines()} if log_path.exists() else set()
    files = [f for f in cfg.cad.model_files(cfg.seed) if Path(f).parent.name not in done]
    print(f"{len(files)} models to project ({len(done)} already in {log_path.name})", flush=True)

    skips, n_views = Counter(), 0
    with ProcessPool(max_workers=workers(args), max_tasks=20) as pool, open(log_path, "a") as log:
        futures = {pool.schedule(process, args=(f, cfg.cad, str(layout.root)), timeout=cfg.cad.timeout):
                   Path(f).parent.name for f in files}
        for fu in tqdm(as_completed(futures), total=len(futures), desc="models"):
            model_id = futures[fu]
            try:
                rec = fu.result()
            except FutureTimeout:                    # HLR hung: the worker was killed, drop its partial output
                for p in layout.root.glob(f"{model_id}_*.json"):
                    p.unlink(missing_ok=True)
                rec = {"id": model_id, "views": 0, "skip": f"timeout: >{cfg.cad.timeout}s"}
            except Exception as e:                   # worker crash (e.g. a segfault in OpenCascade)
                rec = {"id": model_id, "views": 0, "skip": f"worker crash: {e}"}
            log.write(json.dumps(rec) + "\n")
            n_views += rec["views"]
            if rec["skip"]:
                skips[rec["skip"].split(":")[0].split("=")[0]] += 1
    print(json.dumps({"models": len(files), "views": n_views, "skipped": dict(skips)}, indent=2))
