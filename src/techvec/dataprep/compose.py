"""
`techvec compose CONFIG`: raw views -> drawings as vectors, <split>/labels/<name>.json and the target
<split>/svg/<name>.svg. Everything about what is drawn is decided here (canvas, hidden edges, duplicates, centre
lines, annotations; see ComposeConfig).

All views of a model go to one split, by the hash of the model id. Each view has its own random stream
(seed, view name), so its drawing does not depend on which other views are processed.
"""
from __future__ import annotations

import hashlib
import math
import random
import shutil
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from tqdm import tqdm

from techvec.config import save_config
from techvec.dataprep.annotate import annotate
from techvec.dataprep.config import ComposeConfig, load, workers
from techvec.dataprep.dedupe import find_duplicates, label_priority
from techvec.dataset.layout import DatasetLayout, ViewsLayout
from techvec.dataset.schema import read_json, write_json


def split_of(model_id: str, test_frac: float) -> str:
    return "test" if int(hashlib.md5(model_id.encode()).hexdigest(), 16) % 1000 < test_frac * 1000 else "train"


def _ceil_to(v: float, k: int) -> int:
    return int(math.ceil(v / k) * k)


def to_canvas(prims, canvas_long: int, margin: float, min_side: int = 320):
    """Model units -> px of a canvas: scaled to canvas_long, y flipped, centred. Returns (prims, w, h) or None for
    a view without extent. Sides are multiples of 8 and at least min_side (narrow views get wider margins)."""
    allp = np.array([p for pr in prims for p in pr["pts"]], dtype=float)
    lo, hi = allp.min(0), allp.max(0)
    span = hi - lo
    if span.max() < 1e-9:
        return None
    s = canvas_long * (1 - 2 * margin) / span.max()
    cw, ch = span[0] * s, span[1] * s
    w = max(_ceil_to(cw + 2 * margin * canvas_long, 8), min_side)
    h = max(_ceil_to(ch + 2 * margin * canvas_long, 8), min_side)
    off = np.array([(w - cw) / 2, (h - ch) / 2])

    def T(p):
        q = (np.asarray(p, float) - lo) * s + off
        return [float(q[0]), float(h - q[1])]

    out = []
    for pr in prims:
        q = dict(pr)
        q["pts"] = [T(p) for p in pr["pts"]]
        for k in ("p0", "pm", "p1", "center"):
            if k in q:
                q[k] = T(q[k])
        for k in ("r", "rx", "ry"):
            if k in q:
                q[k] = float(q[k] * s)
        if "angle" in q:
            q["angle"] = -q["angle"]             # y is flipped
        out.append(q)
    return out, w, h


def centre_marks(prims, w, h, min_r=6.0, ext_k=0.25, min_ext=4.0):
    """Centre lines of visible full circles (ISO 128: thin long-dash dotted): a cross through the centre along the
    view axes, a little beyond the circle."""
    out = []
    for p in prims:
        if p.get("type") != "circle" or not p.get("in_gt") or p.get("r", 0) < min_r:
            continue
        (cx, cy), r = p["center"], p["r"]
        L = r + max(min_ext, ext_k * r)

        def inside(x, y):
            return min(max(x, 0.0), w - 1.0), min(max(y, 0.0), h - 1.0)

        for a, b in ((inside(cx - L, cy), inside(cx + L, cy)), (inside(cx, cy - L), inside(cx, cy + L))):
            out.append({"visible": True, "edge": "center", "line_type": "dashdot", "type": "line",
                        "p0": list(a), "p1": list(b), "pts": [list(a), list(b)], "in_gt": True})
    return out


def target_svg(prims, w, h) -> str:
    """Vector target: one M / L path per primitive (DeepSketch reads polylines only)."""
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
             '<g fill="none" stroke="black" stroke-width="1">']
    for pr in prims:
        pts = pr["pts"]
        d = " ".join(f"{'L' if i else 'M'} {x:.3f} {y:.3f}" for i, (x, y) in enumerate(pts))
        parts.append(f'<path d="{d}"/>')
    parts += ["</g>", "</svg>"]
    return "\n".join(parts)


def compose_view(view: dict, cfg: ComposeConfig, rng: random.Random):
    """ViewRecord -> (labels, svg text, stats) or (None, None, {"skip": reason})."""
    prims = view["primitives"]
    hidden = [p for p in prims if not p["visible"]]
    show_hidden = bool(hidden) and len(hidden) <= cfg.max_hidden and rng.random() < cfg.hidden_p
    canvas_long = rng.randint(*cfg.size)
    margin = rng.uniform(*cfg.margin) if cfg.margin[1] > cfg.margin[0] else cfg.margin[0]
    r = to_canvas(prims, canvas_long, margin, cfg.min_side)
    if r is None:
        return None, None, {"skip": "no extent"}
    prims, w, h = r
    stats = Counter()
    drawn = [p for p in prims if p["visible"] or show_hidden]
    dup = find_duplicates([p["pts"] for p in drawn], label_priority(drawn)) if drawn else []
    for p, d in zip(drawn, dup):
        p["dup"] = bool(d)
    stats["duplicates"] = int(np.sum(dup))
    for p in prims:
        p["in_gt"] = (p["visible"] or show_hidden) and not p.get("dup", False)
    if rng.random() < cfg.centre_p:
        marks = centre_marks(prims, w, h)
        prims += marks
        stats["centre_lines"] = len(marks)
    ann = None
    if rng.random() < cfg.annotate_p:
        ann = annotate(prims, w, h, np.random.default_rng(rng.randrange(1 << 32)))
        prims += ann.lines
        w, h = ann.w, ann.h
        stats["annotated"] = 1
    target = [p for p in prims if p["in_gt"]]
    if sum(len(p["pts"]) for p in target) > cfg.max_points:
        return None, None, {"skip": "too dense"}
    labels = {"id": view["id"], "view": view["view"], "source": view["source"], "width": w, "height": h,
              "hidden_in_gt": show_hidden, "primitives": prims}
    if ann is not None:
        labels["annotations"] = ann.to_dict()
    stats["hidden_in_gt"] = int(show_hidden)
    return labels, target_svg(target, w, h), dict(stats)


_JOB = {}


def _init(cfg, seed, views_root, split_roots):
    _JOB.update(cfg=cfg, seed=seed, views=ViewsLayout(Path(views_root)),
                splits={k: DatasetLayout(Path(v)) for k, v in split_roots.items()})


def _work(name):
    view = read_json(_JOB["views"].view(name))
    split = split_of(view["id"], _JOB["cfg"].test_frac)
    if split not in _JOB["splits"]:
        return name, split, {"skip": f"no {split} split in the config"}
    labels, svg, stats = compose_view(view, _JOB["cfg"], random.Random(f"{_JOB['seed']}:{name}"))
    if labels is not None:
        ds = _JOB["splits"][split]
        write_json(ds.labels(name), labels)
        ds.svg(name).write_text(svg)
    return name, split, stats


def main():
    cfg, args = load(__doc__, need=("views_dir", "splits", "compose"), overwrite=True)
    roots = {k: DatasetLayout(v) for k, v in cfg.splits.items()}
    for ds in roots.values():
        if ds.labels_dir.exists() and any(ds.labels_dir.iterdir()):
            if not args.overwrite:
                raise SystemExit(f"{ds.labels_dir} is not empty: remove the dataset or pass --overwrite")
            shutil.rmtree(ds.labels_dir)
            shutil.rmtree(ds.svg_dir, ignore_errors=True)
        ds.labels_dir.mkdir(parents=True, exist_ok=True)
        ds.svg_dir.mkdir(parents=True, exist_ok=True)
        save_config(ds.root, cfg, name="compose_config.yaml")
    names = ViewsLayout(cfg.views_dir).names()
    if cfg.cad is not None:                       # views_dir may hold more models (a larger cad.limit)
        models = {Path(f).parent.name for f in cfg.cad.model_files(cfg.seed)}
        names = [n for n in names if n.rsplit("_", 1)[0] in models]
    print(f"{len(names)} views of {cfg.views_dir}", flush=True)
    per_split, skips, totals = Counter(), Counter(), Counter()
    init = (cfg.compose, cfg.seed, str(cfg.views_dir), {k: str(v) for k, v in cfg.splits.items()})
    with Pool(workers(args), initializer=_init, initargs=init) as pool:
        for _name, split, stats in tqdm(pool.imap_unordered(_work, names, chunksize=8), total=len(names)):
            if "skip" in stats:
                skips[stats["skip"]] += 1
                continue
            per_split[split] += 1
            totals.update(stats)
    print({"views": dict(per_split), "skipped": dict(skips), **totals})
