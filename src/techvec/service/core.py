"""
The part of the service that does not depend on the web framework: the models, the config of a request, one call
of the pipeline. app.py (FastAPI) and ui.py (Gradio) both go through `Service.run`.

Every request runs the pipeline of configs/service.yaml with the form fields of Params put in (request_config).
Models: the S1 and S2 of that config (weights/techvec/udf.pth, weights/deepsketch/ndc_light.pth) and the text
model weights/techvec/udf_text.pth (optional; loaded at its first request). Networks are loaded once and shared by
all requests. One GPU, so requests are processed one at a time (a lock); the service keeps no other state.
"""
from __future__ import annotations

import hashlib
import io
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

from techvec.pipeline import VectorizeConfig

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/service.yaml"
UDF_TEXT = ROOT / "weights/techvec/udf_text.pth"   # S1 trained not to draw text, with a text head
MAX_PIXELS = 40_000_000                 # refuse larger uploads (decompression bombs)
TEXT_MODES = ("none", "heuristic", "head", "head_image")
MODELS = ("main", "text")


@dataclass
class Params:
    """User-facing parameters (thesis table 5.3) plus the optional stages of the pipeline. The defaults are the
    values of configs/service.yaml."""
    max_size: int = 1024          # long side of the image before processing, px
    primitives: bool = True       # fit lines / arcs / Bezier curves (False: polylines of the networks)
    tol: float = 1.25             # max deviation of a primitive from the lines, px
    merge_double: bool = True     # merge double contours of thick lines
    snap_deg: float = 2.0         # snap almost horizontal / vertical segments, degrees (0 = off)
    refine: bool = False          # level 2: primitives fitted to the distance field (slower, ~10-30 s)
    linetypes: bool = False       # continuous / dashed / dash-dot
    text: str = "none"            # none | heuristic | head | head_image (InferenceConfig.text)
    model: str = "main"           # S1 that draws the field: main | text (trained not to draw text)
    output: str = "svg"           # svg | json | dxf

    def check(self):
        if not 256 <= self.max_size <= 8192:
            raise ValueError("max_size must be within 256..8192")
        if not 0.25 <= self.tol <= 10:
            raise ValueError("tol must be within 0.25..10")
        if not 0 <= self.snap_deg <= 15:
            raise ValueError("snap_deg must be within 0..15")
        if self.text not in TEXT_MODES:
            raise ValueError("text must be " + ", ".join(TEXT_MODES))
        if self.model not in MODELS:
            raise ValueError("model must be " + ", ".join(MODELS))
        if self.output not in ("svg", "json", "dxf"):
            raise ValueError("output must be svg, json or dxf")
        if self.output == "dxf" and not self.primitives:
            raise ValueError("DXF needs primitives (primitives=true)")
        return self

    def needs_text_model(self) -> bool:
        return self.model == "text" or self.text in ("head", "head_image")


def request_config(base: VectorizeConfig, p: Params, udf_text: Path = UDF_TEXT) -> VectorizeConfig:
    """The pipeline of one request: the service config with the form fields put in. The main model has no text
    head, so the text head modes take the text from the text model (inference.text_udf)."""
    d = base.to_dict()
    inference = d["inference"]
    inference["resize_to"] = p.max_size
    inference["text"] = p.text
    if p.model == "text":
        inference["udf"] = udf_text
    elif p.text in ("head", "head_image"):
        inference["text_udf"] = udf_text
    if p.primitives:
        d["fit"] = {**d["fit"], "tol": p.tol, "double": p.merge_double, "snap_deg": p.snap_deg}
        d["level2"] = {**(d["level2"] or {}), "tol": p.tol} if p.refine else None
        d["linetypes"] = p.linetypes
    else:
        d["fit"], d["level2"], d["linetypes"] = None, None, False
    return VectorizeConfig.from_dict(d)


@dataclass
class Result:
    name: str
    svg: str
    stats: dict
    timings: dict
    drawing: object = None        # pipeline.Drawing (primitives) or None (polylines)

    def dxf_bytes(self) -> bytes:
        if self.drawing is None:
            raise ValueError("DXF needs primitives (primitives=true)")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "drawing.dxf"
            self.drawing.save_dxf(p)
            return p.read_bytes()


def _sha(path, n=12):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _plain(v):
    """fit statistics -> JSON (numpy scalars, tuples)."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if hasattr(v, "item"):
        return v.item()
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    return str(v)


def load_image(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    if img.width * img.height > MAX_PIXELS:
        raise ValueError(f"image too large: {img.width}x{img.height} (max {MAX_PIXELS} px)")
    img.load()
    return img


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


class Service:
    def __init__(self, device: str | None = None, config: Path = CONFIG):
        """device: cuda | cpu; default: inference.device of the config, where auto = cuda if available."""
        import torch

        from techvec.inference.predictor import Networks
        cfg = VectorizeConfig.from_yaml(config)
        device = device or cfg.inference.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        inference = {**cfg.inference.to_dict(), "device": device, "udf": resolve(cfg.inference.udf),
                     "ndc": resolve(cfg.inference.ndc)}
        self.cfg = VectorizeConfig.from_dict({**cfg.to_dict(), "inference": inference})
        self.device = device
        self.udf_text = UDF_TEXT if UDF_TEXT.exists() else None
        self.loaded = {}                        # {(weights, device): (net, model config)}, see Networks.load
        Networks.load(self.cfg.inference, self.loaded)     # the main models before the first request
        self.lock = threading.Lock()
        self.started = time.strftime("%Y-%m-%d %H:%M:%S")
        self.requests = 0

    # ------------------------------------------------------------------ info

    def health(self) -> dict:
        import torch
        gpu = None
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            gpu = {"name": torch.cuda.get_device_name(0), "memory_free_mb": free // 2**20,
                   "memory_total_mb": total // 2**20}
        return {"status": "ok", "device": self.device, "cuda_available": torch.cuda.is_available(), "gpu": gpu,
                "busy": self.lock.locked(), "requests": self.requests, "started": self.started}

    def config(self) -> dict:
        def model(p):
            return p and {"path": os.path.relpath(p, ROOT), "sha256": _sha(p)}
        return {"defaults": asdict(Params()),
                "text_mode_available": self.udf_text is not None,
                "models": {"udf": model(self.cfg.inference.udf), "udf_text": model(self.udf_text),
                           "ndc": model(self.cfg.inference.ndc)}}

    # ------------------------------------------------------------------ work

    def run(self, image: Image.Image, p: Params, name="drawing") -> Result:
        from techvec.inference.predictor import Networks, Vectorizer
        from techvec.pipeline import vectorize_image
        p.check()
        if p.needs_text_model() and self.udf_text is None:
            raise ValueError("text model is not available: no weights/techvec/udf_text.pth")
        cfg = request_config(self.cfg, p, self.udf_text)
        # large images run in tiles automatically (InferenceConfig.tile)
        with self.lock:
            self.requests += 1
            try:
                vec = Vectorizer(cfg.inference, Networks.load(cfg.inference, self.loaded))
                if cfg.fit is not None:
                    d = vectorize_image(image, vec, cfg.fit, name=name, linetypes=cfg.linetypes, level2=cfg.level2)
                    return Result(name, d.svg, self._stats(d), _plain(d.timings), d)
                res = vec(image, name)
                return Result(name, polylines_svg(res), {"paths": len(res.strokes)}, _plain(res.timings))
            finally:
                _free_gpu()

    @staticmethod
    def _stats(d) -> dict:
        names = {"L": "line", "A": "arc", "C": "bezier"}
        kinds = {}
        for stroke in d.pieces:                   # [(model, points)] per stroke, or [("circle", model)]
            for m, _ in stroke:
                k = "circle" if isinstance(m, str) else names.get(m["type"], m["type"])
                kinds[k] = kinds.get(k, 0) + 1
        v = d.vectorization
        out = {"strokes": len(d.pieces), "primitives": sum(kinds.values()), "by_type": kinds,
               "input_hw": list(v.input_size), "canvas_hw": list(v.canvas_size),
               "text_boxes": len(v.text_boxes or [])}
        if d.linetypes is not None:
            lt = {}
            for stroke in d.linetypes:
                for t in stroke:
                    t = getattr(t, "kind", str(t))
                    lt[t] = lt.get(t, 0) + 1
            out["linetypes"] = lt
        out["fit"] = _plain(d.fit_stats)
        return out


def polylines_svg(res) -> str:
    from techvec.io.svg import write_strokes_svg
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "lines.svg"
        write_strokes_svg(res.strokes, res.canvas_size, str(p))
        return p.read_text()


def _free_gpu():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
