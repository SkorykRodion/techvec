"""
Examples of the web UI with ready results: each drawing goes through Service.run once with its own parameters,
and the UI shows the saved result when the example is clicked (no processing).

    uv run python scripts/service/build_ui_examples.py            # GPU; writes examples/<name>.<ext> and examples/cache/<name>/

examples/cache/<name>/: drawing.svg, drawing.dxf (when primitives), stats.json ({"stats", "timings"} as the UI shows
them), params.json (core.Params). The inputs are copied from data/real_thesis (Wikimedia Commons, licences in
examples/SOURCES.csv). Rerun after a change of the models or of the pipeline.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from techvec.service.core import Params, Service

SRC = ROOT / "data/real_thesis"
OUT = ROOT / "examples"

# name, file, parameters different from the defaults
EXAMPLES = [
    ("Acotacion", "Acotacion.png", {"linetypes": True}),
    ("Motor_mount", "Motor_mount.png", {"refine": True, "linetypes": True}),
    ("TiposdeCotas", "TiposdeCotas.png", {"text": "head_image", "model": "text", "linetypes": True}),
    ("Sackloch1", "Sackloch1.jpg", {}),
    ("Wickel_Profil2", "Wickel_Profil2.jpg", {"refine": True}),
    ("Mech_draw_1", "Mech_draw_1.png", {"tol": 0.75, "linetypes": True}),
]


def main():
    svc = Service()
    with open(SRC / "sources.csv") as f:
        sources = {r["file"]: r for r in csv.DictReader(f)}
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    rows = []
    for name, file, kw in EXAMPLES:
        src = SRC / file
        dst = OUT / file
        shutil.copyfile(src, dst)
        p = Params(**kw)
        img = Image.open(dst)
        img.load()
        res = svc.run(img, p, "drawing")
        d = OUT / "cache" / name
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        (d / "drawing.svg").write_text(res.svg)
        if res.drawing is not None:
            (d / "drawing.dxf").write_bytes(res.dxf_bytes())
        stats = {"stats": {k: v for k, v in res.stats.items() if k != "fit"}, "timings": res.timings}
        (d / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
        (d / "params.json").write_text(json.dumps({"file": file, "params": asdict(p)}, indent=1))
        s = sources[file]
        rows.append({"file": file, "author": s["author"], "licence": s["licence"], "url": s["url"]})
        print(f"{name}: {res.stats.get('primitives', res.stats.get('paths'))} primitives, "
              f"{res.timings.get('total', 0):.1f} s, {kw}", flush=True)
    with open(OUT / "SOURCES.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["file", "author", "licence", "url"])
        w.writeheader()
        w.writerows(rows)
    (OUT / "cache" / "BUILD.json").write_text(json.dumps(
        {"models": svc.config()["models"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
