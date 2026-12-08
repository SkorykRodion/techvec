"""REST API layer of the web service (techvec.service.app) with a stub instead of the networks: parameters,
output formats, errors. The pipeline itself is covered by the other tests."""
import io
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient
from PIL import Image

from techvec.service.app import create_app
from techvec.service.core import Params, Result

SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="10" viewBox="0 0 20 10"><path d="M 0 0 L 9 9"/></svg>'


class FakeDrawing:
    def save_dxf(self, path):
        Path(path).write_text("0\nEOF\n")


class FakeService:
    udf_text = None

    def __init__(self):
        self.calls = []

    def health(self):
        return {"status": "ok", "device": "cpu"}

    def config(self):
        return {"defaults": Params().__dict__}

    def run(self, image, p, name="drawing"):
        p.check()
        if p.needs_text_model() and self.udf_text is None:
            raise ValueError("text mode is not available")
        self.calls.append((image.size, p, name))
        return Result(name, SVG, {"primitives": 1, "by_type": {"line": 1}}, {"total": 0.1},
                      FakeDrawing() if p.primitives else None)


def png(w=40, h=30):
    buf = io.BytesIO()
    Image.new("L", (w, h), 255).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def client():
    svc = FakeService()
    return TestClient(create_app(svc, ui=False)), svc


def post(c, **form):
    return c.post("/vectorize", files={"file": ("part.png", png(), "image/png")}, data=form)


def test_health_and_config(client):
    c, _ = client
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/config").json()["defaults"]["tol"] == 1.25


def test_svg_default(client):
    c, svc = client
    r = post(c)
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/svg+xml")
    assert r.text == SVG and 'filename="part.svg"' in r.headers["content-disposition"]
    size, p, name = svc.calls[0]
    assert size == (40, 30) and name == "part" and p == Params()


def test_json_and_params(client):
    c, svc = client
    r = post(c, output="json", tol="2", snap_deg="0", merge_double="false", max_size="2048")
    j = r.json()
    assert r.status_code == 200 and j["svg"] == SVG and j["stats"]["primitives"] == 1
    p = svc.calls[0][1]
    assert (p.tol, p.snap_deg, p.merge_double, p.max_size) == (2.0, 0.0, False, 2048)


def test_dxf(client):
    c, _ = client
    r = post(c, output="dxf")
    assert r.status_code == 200 and r.content.endswith(b"EOF\n")
    assert post(c, output="dxf", primitives="false").status_code == 400


@pytest.mark.parametrize("form", [{"max_size": "10"}, {"tol": "0"}, {"output": "pdf"}, {"text": "head"}, {"text": "off"},
                                  {"text": "head_image"}, {"model": "text"}, {"model": "v2"}])
def test_bad_params(client, form):
    c, svc = client
    assert post(c, **form).status_code == 400
    assert not svc.calls


def test_not_an_image(client):
    c, _ = client
    r = c.post("/vectorize", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400


def test_request_config():
    """Form fields -> the pipeline of a request; the service config itself is not changed."""
    from techvec.pipeline import VectorizeConfig
    from techvec.service.core import CONFIG, request_config
    base = VectorizeConfig.from_yaml(CONFIG)
    before = base.to_dict()
    c = request_config(base, Params(), Path("text.pth"))
    assert c == VectorizeConfig.from_dict({**before, "inference": {**before["inference"], "resize_to": 1024}})
    c = request_config(base, Params(max_size=2048, tol=2, merge_double=False, snap_deg=0, refine=True,
                                    linetypes=True, text="head"), Path("text.pth"))
    assert (c.inference.resize_to, c.inference.text, c.inference.udf, c.inference.text_udf) == \
           (2048, "head", base.inference.udf, Path("text.pth"))
    assert (c.fit.tol, c.fit.double, c.fit.snap_deg, c.level2.tol, c.linetypes) == (2.0, False, 0.0, 2.0, True)
    assert c.fit.min_len == base.fit.min_len
    c = request_config(base, Params(model="text", text="head_image"), Path("text.pth"))
    assert (c.inference.udf, c.inference.text_udf, c.inference.text) == (Path("text.pth"), None, "head_image")
    c = request_config(base, Params(primitives=False, refine=True, linetypes=True), Path("text.pth"))
    assert c.fit is None and c.level2 is None and not c.linetypes
    assert base.to_dict() == before


def test_defaults_are_the_service_config():
    """The form defaults are the values of configs/service.yaml, which are those of primitives.yaml."""
    from techvec.pipeline import VectorizeConfig
    from techvec.service.core import CONFIG
    c = VectorizeConfig.from_yaml(CONFIG)
    p = Params()
    assert (p.max_size, p.tol, p.merge_double, p.snap_deg, p.refine, p.linetypes, p.text) == \
           (c.inference.resize_to, c.fit.tol, c.fit.double, c.fit.snap_deg, c.level2 is not None, c.linetypes,
            c.inference.text)
    prim = VectorizeConfig.from_yaml("configs/vectorize/primitives.yaml").to_dict()
    mine = c.to_dict()
    for k in ("udf", "device"):
        del prim["inference"][k], mine["inference"][k]
    assert mine == prim


def test_run_uses_request_config(monkeypatch, tmp_path):
    """Service.run: a Vectorizer per request with that request's settings, on networks loaded once."""
    import techvec.inference.predictor as pred
    import techvec.service.core as core
    loads, used = [], []

    def load(cfg, loaded):
        loads.append((cfg.udf.name, cfg.text_udf and cfg.text_udf.name))
        return "nets"

    class FakeVec:
        def __init__(self, cfg, nets):
            assert nets == "nets"
            self.cfg = cfg

        def __call__(self, image, name):
            used.append((self.cfg.udf.name, self.cfg.text_udf and self.cfg.text_udf.name, self.cfg.text,
                         self.cfg.resize_to))
            return type("R", (), {"strokes": [], "timings": {}})()

    text = tmp_path / "udf_text.pth"
    text.touch()
    monkeypatch.setattr(pred.Networks, "load", staticmethod(load))
    monkeypatch.setattr(pred, "Vectorizer", FakeVec)
    monkeypatch.setattr(core, "polylines_svg", lambda r: SVG)
    monkeypatch.setattr(core, "UDF_TEXT", text)
    s = core.Service("cpu")
    assert s.cfg.inference.device == "cpu" and s.udf_text == text
    for kw in ({}, {"model": "text"}, {"text": "head_image"}, {"text": "heuristic", "max_size": 512}):
        s.run(Image.new("L", (40, 30), 255), Params(primitives=False, **kw))
    assert used == [("udf.pth", None, "none", 1024), ("udf_text.pth", None, "none", 1024),
                    ("udf.pth", "udf_text.pth", "head_image", 1024), ("udf.pth", None, "heuristic", 512)]
    assert s.cfg.inference.text == "none" and s.cfg.inference.resize_to == 1024
