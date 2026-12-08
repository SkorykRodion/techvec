"""pytest entry for the regression harness: `uv run pytest` (needs GPU + weights for predict/train)."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("harness", Path(__file__).parent / "regression" / "harness.py")
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)

NEEDS_WEIGHTS = {"predict": [harness.UDF_WEIGHTS, harness.NDC_WEIGHTS], "refine": [harness.UDF_WEIGHTS, harness.NDC_WEIGHTS], "train": ["weights/deepsketch/udf_light.pth"]}


@pytest.mark.parametrize("stage", list(harness.RUNNERS))
def test_stage(stage):
    missing = [w for w in NEEDS_WEIGHTS.get(stage, []) if not (harness.ROOT / w).exists()]
    if missing:
        pytest.skip(f"weights not found: {missing}")
    assert harness.check(stage) == []
