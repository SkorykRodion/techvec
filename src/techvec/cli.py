"""
Single entry point: `techvec <command> [args]`. Each command is the CLI of one pipeline stage;
its own `--help` lists the options.

Stages in pipeline order:
  cad            STEP CAD models -> views/ (raw 2D edges of every view)          [datagen env: OpenCascade]
  compose        views/ -> drawings as vectors: labels/, svg/ (hidden lines, annotations, split)
  raster         labels/ -> png/<v>/, ann/<v>/, styles/<v>/ (one raster per style variant)
  targets        training targets keypt/ + gt/ from svg/
  check-loader   load every training sample once (dataset sanity check)
  train          fine-tune the UDF network
  train-ndc      fine-tune the NDC network on the UDF network's predicted fields
  vectorize      image(s) -> SVG: primitives (lines / arcs / Bezier), or the strokes of the networks with fit: null
  run            `vectorize` over a test set or an image folder -> runs/<exp>/ (what the evaluation reads)
  fit            polylines of a run (any method) -> primitives in another run
  text-eval      text masking (S1 text head vs rule-based) against the v3 annotation labels
  linetypes      line type classification (continuous / dashed / dash-dot) against the labels
  level2         level-2 experiment: level 1 vs energy on the distance field (A) vs field decomposition (B)
  eval           runs against the labels of a test set: geometry (accuracy, compactness) | topology (CPU)
  compare        side-by-side panels for images without ground truth
  baselines      potrace / skeleton+RDP baselines in the same runs/ format
  serve          web service: REST API (/vectorize, /health, /config) + web UI (/ui)
"""
import importlib
import sys

COMMANDS = {
    "cad": "techvec.cad.extract",
    "compose": "techvec.dataprep.compose",
    "raster": "techvec.dataprep.raster",
    "targets": "techvec.dataprep.targets.build",
    "check-loader": "techvec.training.check_loader",
    "train": "techvec.training.train_udf",
    "train-ndc": "techvec.training.train_ndc",
    "text-eval": "techvec.evaluation.text_eval",
    "vectorize": "techvec.pipeline",
    "run": "techvec.runs",
    "fit": "techvec.geometry.fit_svg",
    "level2": "techvec.evaluation.level2",
    "linetypes": "techvec.evaluation.linetypes",
    "eval": "techvec.evaluation.eval",
    "compare": "techvec.evaluation.compare",
    "baselines": "techvec.evaluation.baselines",
    "serve": "techvec.service.app",
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(__doc__)
        sys.exit(0 if argv and argv[0] in ("-h", "--help") else 2)
    cmd, rest = argv[0], argv[1:]
    # stage CLIs parse sys.argv themselves; heavy imports happen only for the chosen stage
    sys.argv = [f"techvec {cmd}", *rest]
    importlib.import_module(COMMANDS[cmd]).main()


if __name__ == "__main__":
    main()
