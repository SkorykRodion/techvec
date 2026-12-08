"""
Regression harness: runs each pipeline stage through its CLI on a frozen input set and compares
the result with reference outputs produced by the pre-refactor code.

  python tests/regression/harness.py make-refs [stage ...]   # (re)write tests/data/regression/ref/
  python tests/regression/harness.py check     [stage ...]   # compare against ref, exit 1 on mismatch
  (pytest tests/regression also runs `check`)

Stages: dataprep (cad -> compose -> raster), targets, predict, fit, train (two seeded epochs, losses compared), vectorize (one pass, must equal ref/fit), refine (vectorize with level2 and linetypes). Commands for each stage live in COMMANDS; a refactor that moves
code only has to update those, the comparison logic stays. The references were produced by the pre-refactor
code (commit 514a146, two-project layout) and reproduced by the src/techvec layout. ref/dataprep replaced
ref/render when dataset generation was split into steps (new random streams, so new references).

All stages are deterministic and compared exactly. (Until phase 2, predict varied between runs because stroke
grouping picked start points with an unseeded random.sample; it was compared geometrically. The references for
predict and fit were regenerated once it became deterministic, after checking the new output was within that
tolerance of the old references. compare_geometric is kept for comparisons across machines / GPUs.)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data" / "regression"
REF = DATA / "ref"

UDF_WEIGHTS = os.environ.get("TECHVEC_UDF", "models/D2026-10-12T17-15-37-abc_v2_resume/best_val_udf.pth")
NDC_WEIGHTS = os.environ.get("TECHVEC_NDC", "weights/deepsketch/ndc_light.pth")

# two tiny seeded epochs fine-tuning the light pretrained UDF net (tests/data/regression/train.yaml)
TRAIN_ARGS = lambda ds: [str(DATA / "train.yaml"), "--set", f"data.train={ds}", "--set", f"data.val={ds}",
                         "--set", "init=" + str(ROOT / os.environ.get("TECHVEC_UDF_INIT", "weights/deepsketch/udf_light.pth"))]

PREDICT_CHAMFER_MAX = 0.15   # px, mean symmetric distance
PREDICT_WITHIN1_MIN = 0.99   # share of points within 1 px, both directions
PREDICT_PATHS_TOL = 0.10     # relative difference in number of paths ...
PREDICT_PATHS_ABS = 2        # ... or this many, whichever is larger (old code itself flips 5 <-> 6 paths on small drawings)

# ---------------------------------------------------------------------------- stage commands


def _uv(group, *args):
    # datagen (numpy 2 + OpenCascade) conflicts with ml (numpy 1 + torch) -> separate venv, see README
    if group == "datagen":
        return ["env", "UV_PROJECT_ENVIRONMENT=.venv-datagen", "uv", "run", "--project", str(ROOT),
                "--no-default-groups", "--group", "datagen", *args]
    return ["uv", "run", "--project", str(ROOT), *args]


MODELS = ("--set", f"inference.udf={ROOT / UDF_WEIGHTS}", "--set", f"inference.ndc={ROOT / NDC_WEIGHTS}")

COMMANDS = {
    "cad": lambda cfg: _uv("datagen", "techvec", "cad", str(cfg), "--workers", "1"),
    "compose": lambda cfg: _uv("ml", "techvec", "compose", str(cfg), "--workers", "1"),
    "raster": lambda cfg: _uv("ml", "techvec", "raster", str(cfg), "--workers", "1"),
    "targets": lambda cfg: _uv("ml", "techvec", "targets", str(cfg), "--workers", "2"),
    "predict": lambda inp, out: _uv("ml", "techvec", "vectorize", str(ROOT / "configs/vectorize/lines.yaml"),
                                    str(inp), str(out), *MODELS),
    "fit": lambda run, out: _uv("ml", "techvec", "fit", str(ROOT / "configs/vectorize/primitives.yaml"),
                                str(run), str(out), "--workers", "2"),
    "train": lambda ds: _uv("ml", "techvec", "train", *TRAIN_ARGS(ds)),
    "vectorize": lambda inp, out, *extra: _uv("ml", "techvec", "vectorize",
                                              str(ROOT / "configs/vectorize/primitives.yaml"), str(inp), str(out),
                                              *MODELS, *extra),
}


def sh(cmd, cwd=ROOT):
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r


# ---------------------------------------------------------------------------- stage runners -> output dir


# every branch of dataset generation: hidden lines (random), centre lines, annotations; a random, a scan and a
# fixed raster style
DATAPREP_CONFIG = """
seed: 0
views_dir: {out}/views
splits: {{train: {out}/train, test: {out}/test}}
cad: {{step_dir: {step}}}
compose: {{centre_p: 1.0, annotate_p: 1.0}}
raster:
  variants:
    - {{}}
    - {{scan: {{p: 1.0}}}}
    - {{regimes: {{uniform: 1}}, width: [2.2, 3.4], scan: {{p: 0}}}}
"""


def run_dataprep(out: Path) -> Path:
    cfg = out / "dataprep.yaml"
    cfg.write_text(DATAPREP_CONFIG.format(out=out, step=DATA / "step"))
    for step in ("cad", "compose", "raster"):
        sh(COMMANDS[step](cfg))
    # the model lands in train or test depending on the hash of its id; keep whichever got it
    got = [d for d in (out / "train", out / "test") if any((d / "labels").iterdir())]
    assert len(got) == 1, f"expected the model in exactly one split, got {got}"
    res = out / "result"
    skip = shutil.ignore_patterns("*_config.yaml", "cad_log.jsonl", "img_index.txt")
    shutil.copytree(out / "views", res / "views", ignore=skip)
    shutil.copytree(got[0], res / "dataset", ignore=skip)
    return res


def run_targets(out: Path) -> Path:
    ds = out / "ds"
    shutil.copytree(DATA / "targets_svg", ds / "svg")
    cfg = out / "dataprep.yaml"
    cfg.write_text(f"splits: {{train: {ds}}}\n")
    sh(COMMANDS["targets"](cfg))
    res = out / "result"
    for sub in ("keypt", "gt"):
        shutil.copytree(ds / sub, res / sub)
    return res


def run_predict(out: Path) -> Path:
    res = out / "result"
    sh(COMMANDS["predict"](DATA / "images", res))
    (res / "config.yaml").unlink()                                # the command line (temporary paths)
    return res


def run_fit(out: Path) -> Path:
    """Fits primitives to the *reference* predictions, so this stage is tested in isolation."""
    run = out / "run"
    (run / "svg").mkdir(parents=True)
    (run / "input").mkdir()
    shutil.copytree(REF / "predict", run / "svg" / "b")
    shutil.copytree(DATA / "images", run / "input" / "b")
    sh(COMMANDS["fit"](run, out / "fit"))
    return out / "fit" / "svg" / "b"


def run_train(out: Path) -> Path:
    """Two tiny seeded epochs on the 2 views that have reference targets -> metrics.csv."""
    ds = out / "ds"
    shutil.copytree(DATA / "train_png", ds / "png")              # rasters of targets_svg (from abc_ds_test)
    shutil.copytree(DATA / "targets_svg", ds / "svg")
    for sub in ("keypt", "gt"):
        shutil.copytree(REF / "targets" / sub, ds / sub)
    sh(COMMANDS["train"](ds), cwd=out)                          # checkpoints go to ./models
    runs = sorted((out / "models").glob("*-smoke"))
    assert runs, "no model folder written"
    assert list(runs[-1].glob("*.pth")), "no checkpoint written"
    res = out / "result"
    res.mkdir()
    shutil.copy(runs[-1] / "metrics.csv", res / "metrics.csv")   # seeded -> losses are reproducible
    return res


def run_vectorize(out: Path) -> Path:
    """One-pass pipeline; must equal lines (predict) followed by fit through files (ref/fit)."""
    sh(COMMANDS["vectorize"](DATA / "images", out / "result"))
    (out / "result" / "config.yaml").unlink(missing_ok=True)      # the command line (temporary paths)
    return out / "result"


def run_refine(out: Path) -> Path:
    """Level 2 and line types in the one-pass pipeline (level2, linetypes); exact against ref/refine."""
    sh(COMMANDS["vectorize"](DATA / "images", out / "result", "--set", "level2={}", "--set", "linetypes=true"))
    (out / "result" / "config.yaml").unlink(missing_ok=True)
    return out / "result"


RUNNERS = {"dataprep": run_dataprep, "targets": run_targets, "predict": run_predict, "fit": run_fit, "train": run_train,
           "vectorize": run_vectorize, "refine": run_refine}

# ---------------------------------------------------------------------------- comparison


def _files(d: Path):
    return sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())


def compare_exact(got: Path, ref: Path) -> list[str]:
    errs = []
    gf, rf = _files(got), _files(ref)
    if gf != rf:
        errs.append(f"file sets differ: missing {sorted(set(rf) - set(gf))}, extra {sorted(set(gf) - set(rf))}")
    for name in sorted(set(gf) & set(rf)):
        a, b = got / name, ref / name
        if name.endswith(".npz"):
            za, zb = np.load(a, allow_pickle=True), np.load(b, allow_pickle=True)
            if sorted(za.files) != sorted(zb.files):
                errs.append(f"{name}: keys differ")
                continue
            for k in za.files:
                x, y = za[k], zb[k]
                same = (x.shape == y.shape and (np.array_equal(x, y) if x.dtype != object
                                                 else repr(x.tolist()) == repr(y.tolist())))
                if not same:
                    errs.append(f"{name}[{k}] differs")
        elif name.endswith(".json"):
            if json.loads(a.read_text()) != json.loads(b.read_text()):
                errs.append(f"{name} differs")
        elif a.read_bytes() != b.read_bytes():
            errs.append(f"{name} differs")
    return errs


def _svg_points(svg: Path):
    from svgpathtools import svg2paths
    paths, _ = svg2paths(str(svg))
    pts = []
    for p in paths:
        for seg in p:
            n = max(2, int(seg.length() / 0.5) + 1)
            pts.extend(seg.point(t) for t in np.linspace(0, 1, n))
    return np.array([[z.real, z.imag] for z in pts]), len(paths)


def compare_geometric(got: Path, ref: Path) -> list[str]:
    from scipy.spatial import cKDTree
    errs = []
    gf, rf = _files(got), _files(ref)
    if gf != rf:
        errs.append(f"file sets differ: missing {sorted(set(rf) - set(gf))}, extra {sorted(set(gf) - set(rf))}")
    for name in sorted(set(gf) & set(rf)):
        (A, na), (B, nb) = _svg_points(got / name), _svg_points(ref / name)
        if len(A) == 0 or len(B) == 0:
            if len(A) != len(B):
                errs.append(f"{name}: one side empty")
            continue
        da, db = cKDTree(B).query(A)[0], cKDTree(A).query(B)[0]
        chamfer = (da.mean() + db.mean()) / 2
        within1 = min((da <= 1).mean(), (db <= 1).mean())
        line = f"{name}: chamfer={chamfer:.3f} within1px={within1:.3f} paths={na}/{nb}"
        if chamfer > PREDICT_CHAMFER_MAX or within1 < PREDICT_WITHIN1_MIN or abs(na - nb) > max(PREDICT_PATHS_ABS, PREDICT_PATHS_TOL * nb):
            errs.append(line)
        else:
            print("  ok " + line)
    return errs


COMPARE = {"dataprep": compare_exact, "targets": compare_exact, "predict": compare_exact, "fit": compare_exact,
           "train": compare_exact, "vectorize": lambda got, ref: compare_exact(got, REF / "fit"),
           "refine": compare_exact}

# ---------------------------------------------------------------------------- entry points


def make_ref(stage: str):
    if stage == "vectorize":
        print("ref/vectorize: no own reference, compared with ref/fit")
        return
    with tempfile.TemporaryDirectory() as tmp:
        res = RUNNERS[stage](Path(tmp))
        dst = REF / stage
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(res, dst)
    print(f"ref/{stage}: {len(_files(REF / stage))} files")


def check(stage: str) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        res = RUNNERS[stage](Path(tmp))
        return COMPARE[stage](res, REF / stage)


def main(argv):
    if not argv or argv[0] not in ("make-refs", "check"):
        sys.exit(__doc__)
    stages = argv[1:] or list(RUNNERS)
    failed = False
    for s in stages:
        print(f"== {argv[0]} {s}", flush=True)
        if argv[0] == "make-refs":
            make_ref(s)
        else:
            errs = check(s)
            for e in errs:
                print("  FAIL " + e)
            print(f"  {s}: {'FAIL' if errs else 'ok'}", flush=True)
            failed |= bool(errs)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
