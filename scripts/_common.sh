# Sourced by every scripts/**/*.sh: run from the repo root, stop at the first error, the models of the thesis.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
unset VIRTUAL_ENV
export PYTHONUNBUFFERED=1
TV="uv run techvec"
LINES=configs/vectorize/lines.yaml        # the networks only (strokes): the settings of every run in the thesis
PRIM=configs/vectorize/primitives.yaml    # the same + level 1 primitives (also the config of `techvec fit`)
DATAGEN="env UV_PROJECT_ENVIRONMENT=.venv-datagen uv run --no-default-groups --group datagen techvec"
mkdir -p logs

# S1 models (configs/train/*.yaml made them) and the S2 of every run
BASE=weights/deepsketch/udf_light.pth                                  # upstream DeepSketch light
FT=models/D2026-10-11T11-07-39-abc_full/best_val_udf.pth               # stage 1: fine-tuned on dataset v1
V2=models/D2026-10-12T17-15-37-abc_v2_resume/best_val_udf.pth          # stage 2: the main model
TX=models/D2026-11-18T12-32-39-v3_text/best_val_udf.pth                # stage 3: the text model
NDC=weights/deepsketch/ndc_light.pth

# ONLY=a,b: run only the parts named (default: all)
part() { [[ -z "${ONLY:-}" || ",$ONLY," == *",$1,"* ]]; }
models() { echo "--set inference.udf=$1 --set inference.ndc=$NDC"; }
