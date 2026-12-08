"""Input files: formats, 16-bit images, the same shrinking for the baselines and for the networks."""
import numpy as np
from PIL import Image

from techvec.evaluation.baselines import shrink
from techvec.inference.config import InferenceConfig
from techvec.inference.predictor import Vectorizer
from techvec.io.image import IMAGE_EXT, to_gray


def test_extensions_and_names():
    for f in ("a.tif", "a.tiff", "a.webp", "a.png"):
        assert f.endswith(IMAGE_EXT)


def test_16_bit(tmp_path):
    a = np.full((20, 30), 60000, np.uint16)
    a[10] = 1000
    f = tmp_path / "a.tif"
    Image.fromarray(a).save(f)
    g = np.asarray(to_gray(Image.open(f)))
    assert g.dtype == np.uint8 and g[0, 0] == 234 and g[10, 0] == 3


def test_tiff_modes(tmp_path):
    for mode in ("1", "L", "RGB"):
        f = tmp_path / f"{mode}.tiff"
        Image.new(mode, (30, 20), 0).save(f)
        assert to_gray(Image.open(f)).mode == "L"


def test_shrink_as_predict():
    a = np.random.default_rng(0).integers(0, 255, (976, 1072), np.uint8)
    v = Vectorizer.__new__(Vectorizer)
    v.cfg = InferenceConfig(resize_to=1024, device="cpu")
    net = v.load_image(a).image
    s = shrink(a, 1024)
    assert s.shape == (932, 1024) and (s[:928] == net).all()
    assert shrink(a, 0) is a
