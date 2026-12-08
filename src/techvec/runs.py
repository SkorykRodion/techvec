"""
`techvec run CONFIG --data D --exp E`: vectorize every image of a test set or of an image folder into a run folder,
the format the evaluation commands read (eval, topology, compare, fit):

    runs/<exp>/config.yaml        the resolved config, the command line on top
    runs/<exp>/input/<v>/*.png    the inputs on white (synthetic rasters keep their lines in the alpha channel)
    runs/<exp>/svg/<v>/*.svg      the result: primitives, or the strokes of the networks with fit: null
    runs/<exp>/lines/<v>/*.svg    strokes before fitting (outputs.lines)
    runs/<exp>/debug/<v>/         intermediate results (outputs.debug)
    runs/<exp>/stats.csv          per image: counts, seconds
    runs/<exp>/failed.txt         images that failed, with the error

<v> is a raster variant of a dataset (<data>/png/<v>/), or "real" for a folder of images. Images that already have
their svg are skipped, so an interrupted run continues. Other methods (baselines) write the same layout.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from techvec.io.image import image_files

REAL = "real"       # the variant of a plain image folder


@dataclass(frozen=True)
class RunLayout:
    root: Path

    def input(self, v: str) -> Path:
        return self.root / "input" / str(v)

    def svg(self, v: str) -> Path:
        return self.root / "svg" / str(v)

    def lines(self, v: str) -> Path:
        return self.root / "lines" / str(v)

    def debug(self, v: str) -> Path:
        return self.root / "debug" / str(v)

    def variants(self) -> list[str]:
        return sorted(p.name for p in (self.root / "svg").iterdir() if p.is_dir())


def data_variants(data: Path) -> dict[str, Path]:
    """Image folders of the data: {variant: folder}. A dataset has png/<v>/, anything else is one folder."""
    if (data / "png").is_dir():
        return {p.name: p for p in sorted((data / "png").iterdir()) if p.is_dir()}
    return {REAL: data}


def prepare_inputs(src: Path, dst: Path, limit: int = 0) -> list[Path]:
    """Images of src -> dst/<name>.png on white (RGBA: lines in the alpha channel, as a scan or a drawing would
    have them). Existing files are kept. Returns the prepared files."""
    dst.mkdir(parents=True, exist_ok=True)
    files = image_files(src)
    if limit:
        files = files[:limit]
    out = []
    for f in files:
        png = dst / f"{f.stem}.png"
        if not png.exists():
            im = Image.open(f)
            if im.mode in ("RGBA", "LA"):
                bg = Image.new("RGB", im.size, (255, 255, 255))
                bg.paste(im.convert("RGB"), mask=im.getchannel("A"))
                im = bg
            im.convert("RGB").save(png)
        out.append(png)
    return out


def write_stats(path: Path, rows: list[dict]):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)


def main():
    from techvec.config import parse_args, save_config
    from techvec.inference.predictor import Vectorizer
    from techvec.pipeline import VectorizeConfig, describe, result_stats, save_result, vectorize_file

    def add_arguments(ap):
        ap.add_argument("--data", type=Path, required=True, help="dataset (png/<v>/) or a folder of images")
        ap.add_argument("--exp", required=True, help="run name -> <runs>/<exp>/")
        ap.add_argument("--runs", type=Path, default=Path("runs"))
        ap.add_argument("--variants", default="", help="comma-separated raster variants (default: all)")
        ap.add_argument("--limit", type=int, default=0, help="first N images of each variant (0 = all)")

    cfg, args = parse_args(VectorizeConfig, __doc__, add_arguments)
    run = RunLayout(args.runs / args.exp)
    sources = data_variants(args.data.expanduser())
    if args.variants:
        sources = {v: sources[v] for v in args.variants.split(",")}
    run.root.mkdir(parents=True, exist_ok=True)
    save_config(run.root, cfg)

    vec = Vectorizer(cfg.inference)
    rows, failed = [], []
    for v, src in sources.items():
        inputs = prepare_inputs(src, run.input(v), args.limit)
        print(f"[{args.exp}] {v}: {len(inputs)} images", flush=True)
        for png in inputs:
            svg = run.svg(v) / f"{png.stem}.svg"
            if svg.exists():
                continue
            try:
                result = vectorize_file(vec, cfg, png)
            except Exception as e:  # one bad image must not stop the run
                failed.append(f"{v}/{png.name}\t{type(e).__name__}: {e}")
                print(f"{png.name}: ERROR {type(e).__name__}: {e}", flush=True)
                continue
            save_result(result, cfg.outputs, svg, run.lines(v) / svg.name, run.debug(v))
            rows.append({"variant": v, "name": png.stem, **result_stats(result)})
            print("  " + describe(png.stem, result), flush=True)
    if rows:
        write_stats(run.root / "stats.csv", rows)
    if failed:
        (run.root / "failed.txt").write_text("\n".join(failed) + "\n")
        print(f"{len(failed)} images failed -> {run.root / 'failed.txt'}")
    print(f"done -> {run.root / 'svg'}")
