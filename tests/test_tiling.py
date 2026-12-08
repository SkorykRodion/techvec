"""Tiled inference (InferenceConfig.tile) gives the same distance field and strokes as the whole image at once.
Both networks are fully convolutional; a tile keeps tile_margin px of context and only its core is stitched in.
CPU, a 256 x 192 drawing in 128 px tiles (4 tiles, every seam crosses lines)."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

UDF = Path("weights/deepsketch/udf_light.pth")
NDC = Path("weights/deepsketch/ndc_light.pth")
pytestmark = pytest.mark.skipif(not (UDF.exists() and NDC.exists()), reason="DeepSketch weights not found")


def drawing():
    im = Image.new("L", (256, 192), 255)
    d = ImageDraw.Draw(im)
    d.rectangle((20, 20, 236, 172), outline=0, width=2)
    d.line((20, 96, 236, 96), fill=0, width=1)                 # along the horizontal seam
    d.line((128, 20, 128, 172), fill=0, width=1)               # along the vertical seam
    d.ellipse((98, 66, 158, 126), outline=0, width=2)          # circle over the tile corner
    d.line((30, 160, 220, 30), fill=0, width=1)                # diagonal through three tiles
    for x in range(40, 120, 12):                               # dashes crossing the vertical seam region
        d.line((x, 140, x + 6, 140), fill=0, width=1)
    return im


@pytest.fixture(scope="module")
def results():
    from techvec.inference.predictor import InferenceConfig, Vectorizer
    out = {}
    for tile in (0, 128):
        vec = Vectorizer(InferenceConfig(udf=UDF, ndc=NDC, device="cpu", resize_to=0, tile=tile, tile_margin=64))
        out[tile] = vec(drawing(), "tiling")
    return out


def test_field_matches(results):
    whole, tiled = results[0], results[128]
    assert whole.distance.shape == tiled.distance.shape
    # canvas units; the clip is a few px, a visible seam would be > 0.1
    assert np.abs(whole.distance - tiled.distance).max() < 0.01


def test_strokes_match(results):
    whole, tiled = results[0], results[128]
    assert len(tiled.strokes) == len(whole.strokes)
    ln = sorted(p.length() for p in whole.strokes)
    lt = sorted(p.length() for p in tiled.strokes)
    assert np.allclose(ln, lt, rtol=0.02, atol=1.0)


def test_tiles_cover_axis():
    from techvec.inference.predictor import Vectorizer
    assert Vectorizer._tiles(300, 128) == [(0, 128), (128, 256), (256, 300)]


def test_tile_choice():
    """Automatic: only images larger than one tile with its margins (640 x 640); explicit sizes and 0 as given."""
    from techvec.inference.predictor import InferenceConfig, Vectorizer
    v = Vectorizer.__new__(Vectorizer)
    v.cfg = InferenceConfig()
    assert v.cfg.tile == -1
    assert [v.tile_for(*s) for s in ((640, 640), (648, 640), (1024, 400), (1024, 1024), (4096, 4096))] == \
        [0, 512, 0, 512, 512]
    v.cfg = InferenceConfig(tile=0)
    assert v.tile_for(4096, 4096) == 0
    v.cfg = InferenceConfig(tile=128)
    assert v.tile_for(100, 120) == 0 and v.tile_for(100, 130) == 128


def test_frame_before_crop():
    """Resized to 1024 and cropped to a multiple of 8: the canvas (SVG frame) and the scale come from the resized
    size before the crop, so canvas / original = 2 x resize factor on both axes (fit, eval, line types)."""
    from techvec.inference.predictor import InferenceConfig, Vectorizer
    v = Vectorizer.__new__(Vectorizer)
    v.cfg = InferenceConfig(resize_to=1024, device="cpu")
    arr = np.full((976, 1072), 255, np.uint8)
    arr[100:110, 100:900] = 0
    prep = v.load_image(arr)
    assert prep.image.shape == (928, 1024)               # 976 * 1024 / 1072 = 932 -> cropped to 928
    assert prep.frame == (2 * 932, 2 * 1024)
    assert prep.scale == (2 * 932 / 976, 2 * 1024 / 1072)
