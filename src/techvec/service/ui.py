"""
Gradio web UI (thesis section 5.4): upload, a few sliders and switches, the result over the input, files to download.
Goes through the same core.Service.run as the REST API.
"""
from __future__ import annotations

import base64
import io
import json
import tempfile
from pathlib import Path

import gradio as gr
from PIL import Image

from techvec.service.core import ROOT, Params

CSS = """
.tv-bar {display: flex; gap: 6px; align-items: center; margin-bottom: 6px; flex-wrap: wrap;}
.tv-bar button {padding: 3px 10px; border-radius: 6px; border: 1px solid #666; background: transparent; color: inherit;
                cursor: pointer;}
.tv-bar button.tv-on {background: #e8590c; border-color: #e8590c; color: #fff;}
.tv-bar .tv-hint {opacity: 0.6; font-size: 0.85em; margin-left: auto;}
.tv-view {position: relative; height: 70vh; overflow: hidden; background: #fff; border-radius: 6px; cursor: grab;
          user-select: none;}
.tv-view.tv-drag {cursor: grabbing;}
.tv-pan {position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
         transform-origin: 0 0;}
.tv-stack {position: relative; max-width: 100%; max-height: 100%;}
.tv-stack img {display: block; max-width: 100%; max-height: 70vh; pointer-events: none;}
.tv-stack .tv-in {opacity: 0.25;}
.tv-stack .tv-top {position: absolute; inset: 0; width: 100%; height: 100%;}
.tv-view:not(.tv-mode-prims) .tv-prims, .tv-view.tv-mode-prims .tv-plain {visibility: hidden;}
"""

# pan and zoom of the result panel (wheel: zoom at the cursor, drag: move, double click: reset) and the view switch;
# delegated from the document, because Gradio replaces the panel's HTML on every result
HEAD = """<script>
(() => {
  const state = new WeakMap();
  const get = v => { if (!state.has(v)) state.set(v, {k: 1, x: 0, y: 0}); return state.get(v); };
  const apply = (v, s) => { v.querySelector('.tv-pan').style.transform = `translate(${s.x}px,${s.y}px) scale(${s.k})`; };
  document.addEventListener('wheel', e => {
    const v = e.target.closest('.tv-view'); if (!v) return;
    e.preventDefault();
    const s = get(v), r = v.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
    const k = Math.min(50, Math.max(1, s.k * Math.exp(-e.deltaY * 0.0015))), f = k / s.k;
    s.x = px - (px - s.x) * f; s.y = py - (py - s.y) * f; s.k = k;
    if (k === 1) { s.x = 0; s.y = 0; }
    apply(v, s);
  }, {passive: false});
  let drag = null;
  document.addEventListener('mousedown', e => {
    const v = e.target.closest('.tv-view'); if (!v || e.button !== 0) return;
    e.preventDefault();
    const s = get(v); drag = {v, s, sx: e.clientX, sy: e.clientY, x0: s.x, y0: s.y};
    v.classList.add('tv-drag');
  });
  document.addEventListener('mousemove', e => {
    if (!drag) return;
    drag.s.x = drag.x0 + e.clientX - drag.sx; drag.s.y = drag.y0 + e.clientY - drag.sy; apply(drag.v, drag.s);
  });
  document.addEventListener('mouseup', () => { if (drag) { drag.v.classList.remove('tv-drag'); drag = null; } });
  document.addEventListener('dblclick', e => {
    const v = e.target.closest('.tv-view'); if (!v) return;
    const s = get(v); s.k = 1; s.x = 0; s.y = 0; apply(v, s);
  });
  document.addEventListener('click', e => {
    const b = e.target.closest('.tv-bar button'); if (!b) return;
    const box = b.closest('.tv-box'), v = box.querySelector('.tv-view');
    v.classList.toggle('tv-mode-prims', b.dataset.mode === 'prims');
    box.querySelectorAll('.tv-bar button').forEach(x => x.classList.toggle('tv-on', x === b));
  });
})();
</script>"""

# primitives view: every primitive (one L / A / C command of a path) in its own colour, its ends as dots
PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2")
_ARGS = {"M": 2, "L": 2, "A": 7, "C": 6}


def primitives_svg(svg: str) -> str:
    """The result SVG (paths of M / L / A / C commands, as io.svg writes them) redrawn primitive by primitive."""
    import re
    head = re.search(r"<svg[^>]*>", svg).group(0)
    width = re.search(r'stroke-width="([^"]+)"', svg)
    w = float(width.group(1)) if width else 1.0
    segs, ends = [], set()                     # segs: (primitive index, path d)
    for d in re.findall(r'<path[^>]*\sd="([^"]+)"', svg):
        tok = re.findall(r"[MLAC]|-?[\d.]+(?:e[-+]?\d+)?", d)
        i, start, cur, cmd, own = 0, None, None, None, []
        while i < len(tok):
            if tok[i] in _ARGS:
                cmd = tok[i]
                i += 1
            n = _ARGS[cmd]
            args = tok[i:i + n]
            i += n
            end = (args[-2], args[-1])
            if cmd == "M":
                start = cur = end
            else:
                own.append((cmd, f'M {cur[0]} {cur[1]} {cmd} {" ".join(args)}', cur, end))
                cur = end
        # a full circle is written as two arcs back to the start: one primitive, no joint
        circle = len(own) == 2 and all(c == "A" for c, *_ in own) and cur == start
        k0 = len({k for k, _ in segs})
        for j, (_, s, a, b) in enumerate(own):
            segs.append((k0 if circle else k0 + j, s))
            ends.update([start] if circle else (a, b))
    paths = "".join(f'<path d="{s}" stroke="{PALETTE[k % len(PALETTE)]}"/>' for k, s in segs)
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="{1.6 * w:g}"/>' for x, y in sorted(ends))
    return (f'{head}<g fill="none" stroke-width="{w:g}" stroke-linecap="round">{paths}</g>'
            f'<g fill="#222">{dots}</g></svg>')


def _data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def overlay_html(image, svg: str, show_input: bool) -> str:
    """Result over the faded input in a panel with pan and zoom; switch between the result and its primitives."""
    plain = _data_url(svg.encode(), "image/svg+xml")
    prims = _data_url(primitives_svg(svg).encode(), "image/svg+xml")
    if show_input:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, "PNG")
        base = f'<img class="tv-in" src="{_data_url(buf.getvalue(), "image/png")}" alt="input">'
        layers = f'<img class="tv-top tv-plain" src="{plain}" alt="result">'
    else:
        base = f'<img class="tv-plain" src="{plain}" alt="result">'
        layers = ""
    layers += f'<img class="tv-top tv-prims" src="{prims}" alt="primitives">'
    bar = ('<div class="tv-bar"><button class="tv-on" data-mode="plain">Результат</button>'
           '<button data-mode="prims">Межі примітивів</button>'
           '<span class="tv-hint">колесо: масштаб · перетягування: зсув · подвійний клік: скинути</span></div>')
    return (f'<div class="tv-box">{bar}<div class="tv-view"><div class="tv-pan"><div class="tv-stack">{base}{layers}'
            f'</div></div></div></div>')


TMP_PREFIX = "techvec_ui_"


def _clean_old(max_age=3600):
    """Result files of earlier requests (Gradio has copied them into its own cache by then)."""
    import shutil
    import time
    for d in Path(tempfile.gettempdir()).glob(TMP_PREFIX + "*"):
        try:
            if time.time() - d.stat().st_mtime > max_age:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


EXAMPLES = ROOT / "examples"
PARAM_ORDER = ("max_size", "primitives", "tol", "merge_double", "snap_deg", "refine", "linetypes", "text", "model")


def _image_key(image) -> str:
    """The same drawing gives the same key whether Gradio or PIL opened it (pixels after conversion to RGB)."""
    import hashlib
    im = image.convert("RGB")
    return hashlib.sha1(f"{im.size}".encode() + im.tobytes()).hexdigest()


def cached_examples() -> list[dict]:
    """examples/cache/<name>/ made by scripts/service/build_ui_examples.py: input file, parameters, saved result."""
    out = []
    for d in sorted((EXAMPLES / "cache").glob("*/params.json")):
        meta = json.loads(d.read_text())
        img = EXAMPLES / meta["file"]
        if img.exists() and (d.parent / "drawing.svg").exists():
            out.append({"name": d.parent.name, "image": img, "params": meta["params"], "dir": d.parent})
    return out


def _outputs(image, svg: str, files_src: list[Path], timings: dict, stats: dict, primitives: bool,
             show_input: bool, note: str = ""):
    """view, files, summary and stats of the UI; result files copied to a fresh temporary folder."""
    import shutil
    _clean_old()
    out = Path(tempfile.mkdtemp(prefix=TMP_PREFIX))
    files = []
    for f in files_src:
        files.append(str(shutil.copyfile(f, out / f.name)))
    s = stats.get("stats", {})
    summary = (f"{s.get('primitives', s.get('paths', 0))} {'примітивів' if primitives else 'ламаних'}, "
               f"{timings.get('total', 0):.1f} с{note}")
    return overlay_html(image, svg, show_input), files, summary, stats


def build_ui(get_service) -> gr.Blocks:
    d = Params()

    def run(image, max_size, primitives, tol, merge_double, snap_deg, refine, linetypes, text, model, show_input):
        if image is None:
            raise gr.Error("Завантажте зображення креслення", title="Помилка")
        svc = get_service()
        p = Params(max_size=int(max_size), primitives=primitives, tol=float(tol), merge_double=merge_double,
                   snap_deg=float(snap_deg), refine=refine and primitives, linetypes=linetypes and primitives,
                   text=text, model=model)
        try:
            res = svc.run(image, p, "drawing")
        except ValueError as e:
            raise gr.Error(str(e), title="Помилка")
        work = Path(tempfile.mkdtemp(prefix=TMP_PREFIX))
        src = [work / "drawing.svg"]
        src[0].write_text(res.svg)
        if res.drawing is not None:
            src.append(work / "drawing.dxf")
            src[-1].write_bytes(res.dxf_bytes())
        stats = json.loads(json.dumps({"stats": {k: v for k, v in res.stats.items() if k != "fit"},
                                       "timings": res.timings}))
        return _outputs(image, res.svg, src, res.timings, stats, res.drawing is not None, show_input)

    examples = cached_examples()
    by_key = {}
    for ex in examples:
        im = Image.open(ex["image"])
        im.load()
        by_key[_image_key(im)] = ex

    def load_cached(image, max_size, primitives, tol, merge_double, snap_deg, refine, linetypes, text, model,
                    show_input):
        """Click on an example: its saved result, nothing is processed."""
        ex = by_key.get(_image_key(image)) if image is not None else None
        if ex is None:
            raise gr.Error("Збереженого результату для цього прикладу немає", title="Помилка")
        d = ex["dir"]
        stats = json.loads((d / "stats.json").read_text())
        src = [d / "drawing.svg"] + ([d / "drawing.dxf"] if (d / "drawing.dxf").exists() else [])
        return _outputs(image, (d / "drawing.svg").read_text(), src, stats.get("timings", {}), stats,
                        ex["params"].get("primitives", True), show_input, " (збережений результат прикладу)")

    # delete_cache: uploads and results in Gradio's cache older than an hour, checked every hour
    # options are made first (render=False) so that the examples, which need them as inputs, can stand above them
    max_size = gr.Slider(256, 4096, value=d.max_size, step=128, label="Найбільша сторона перед обробкою, пкс",
                         render=False)
    primitives = gr.Checkbox(value=d.primitives, label="Апроксимація примітивами", render=False)
    tol = gr.Slider(0.5, 4.0, value=d.tol, step=0.25, label="Допуск відхилення, пкс", render=False)
    merge_double = gr.Checkbox(value=d.merge_double, label="Злиття подвійних контурів", render=False)
    snap_deg = gr.Slider(0, 10, value=d.snap_deg, step=0.5,
                         label="Вирівнювання горизонталей і вертикалей, градуси (0 = вимкнено)", render=False)
    refine = gr.Checkbox(value=d.refine, label="Рівень 2: уточнення по полю відстаней (повільніше)", render=False)
    linetypes = gr.Checkbox(value=d.linetypes, label="Типи ліній (штрихові, штрихпунктирні)", render=False)
    text = gr.Radio([("вимкнено", "none"), ("евристика", "heuristic"), ("текстова голова", "head"),
                     ("текстова голова із зафарбовуванням написів", "head_image")],
                    value=d.text, label="Пошук тексту (експериментально)", render=False)
    model = gr.Radio([("основна", "main"), ("навчена не малювати текст", "text")],
                     value=d.model, label="Модель поля відстаней", render=False)
    show_input = gr.Checkbox(value=True, label="Показувати вхід під результатом", render=False)

    # delete_cache: uploads and results in Gradio's cache older than an hour, checked every hour
    with gr.Blocks(title="techvec: векторизація креслень", delete_cache=(3600, 3600)) as demo:
        gr.Markdown("## Векторизація технічних креслень")
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="pil", label="Креслення", image_mode="RGB", height=360)
                inputs = [image, max_size, primitives, tol, merge_double, snap_deg, refine, linetypes, text, model,
                          show_input]
                with gr.Column(scale=2, render=False) as out_col:
                    summary = gr.Markdown()
                    view = gr.HTML(label="Результат")
                    files = gr.File(label="Файли", file_count="multiple")
                    stats = gr.JSON(label="Статистика")
                if examples:
                    rows = [[str(ex["image"]), *(ex["params"].get(k, getattr(d, k)) for k in PARAM_ORDER), True]
                            for ex in examples]
                    gr.Examples(rows, inputs, fn=load_cached, outputs=[view, files, summary, stats],
                                run_on_click=True, cache_examples=False, label="Приклади (збережені результати)",
                                example_labels=[ex["name"] for ex in examples])
                for c in (max_size, primitives, tol, merge_double, snap_deg):
                    c.render()
                with gr.Accordion("Додатково", open=False):
                    for c in (refine, linetypes, text, model, show_input):
                        c.render()
                go = gr.Button("Векторизувати", variant="primary")
            out_col.render()
        go.click(run, inputs, [view, files, summary, stats], concurrency_limit=1)
    return demo
