"""
REST API (thesis table 5.2) with the Gradio UI mounted at /ui:

    POST /vectorize   multipart: file (image) + form fields of core.Params -> SVG, JSON or DXF
    GET  /health      service state, GPU availability
    GET  /config      default parameters, model files and their hashes
    GET  /            web UI (Gradio, served under /ui/)
    GET  /docs        OpenAPI (FastAPI)

    curl -F file=@drawing.png -F output=json localhost:7860/vectorize > drawing.json
    curl -F file=@drawing.png -F output=dxf -o drawing.dxf localhost:7860/vectorize
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response

from techvec.service.core import Params, Service, load_image

_service: Service | None = None


def service() -> Service:
    global _service
    if _service is None:
        _service = Service()
    return _service


def create_app(svc: Service | None = None, ui: bool = True) -> FastAPI:
    global _service
    if svc is not None:
        _service = svc
    app = FastAPI(title="techvec", version="1.0",
                  description="Raster technical drawing -> editable vector drawing (SVG / DXF)")

    @app.get("/health")
    def health():
        return service().health()

    @app.get("/config")
    def config():
        return service().config()

    @app.post("/vectorize")
    async def vectorize(file: UploadFile = File(...),
                        max_size: int = Form(Params.max_size),
                        primitives: bool = Form(Params.primitives),
                        tol: float = Form(Params.tol),
                        merge_double: bool = Form(Params.merge_double),
                        snap_deg: float = Form(Params.snap_deg),
                        refine: bool = Form(Params.refine),
                        linetypes: bool = Form(Params.linetypes),
                        text: str = Form(Params.text),
                        model: str = Form(Params.model),
                        output: str = Form(Params.output)):
        p = Params(max_size=max_size, primitives=primitives, tol=tol, merge_double=merge_double, snap_deg=snap_deg,
                   refine=refine, linetypes=linetypes, text=text, model=model, output=output)
        name = Path(file.filename or "drawing").stem
        try:
            p.check()
            img = load_image(await file.read())
        except Exception as e:  # bad parameters or not an image
            raise HTTPException(400, f"{type(e).__name__}: {e}")
        try:
            # the network and fitting block; run them off the event loop so /health stays responsive
            res = await run_in_threadpool(service().run, img, p, name)
        except ValueError as e:
            raise HTTPException(400, str(e))
        headers = {"X-Processing-Seconds": f"{res.timings.get('total', 0):.2f}"}
        if p.output == "svg":
            return Response(res.svg, media_type="image/svg+xml", headers={
                **headers, "Content-Disposition": f'inline; filename="{name}.svg"'})
        if p.output == "dxf":
            try:
                data = res.dxf_bytes()
            except ValueError as e:
                raise HTTPException(400, str(e))
            return Response(data, media_type="image/vnd.dxf", headers={
                **headers, "Content-Disposition": f'attachment; filename="{name}.dxf"'})
        return JSONResponse({"name": name, "params": p.__dict__, "svg": res.svg, "stats": res.stats,
                             "timings": res.timings}, headers=headers)

    if ui:
        # Gradio under /ui: at / its own /config (read by the page) would collide with ours
        import gradio as gr
        from fastapi.responses import RedirectResponse

        from techvec.service.ui import CSS, HEAD, build_ui

        @app.get("/", include_in_schema=False)
        def root():
            return RedirectResponse("/ui/")

        app = gr.mount_gradio_app(app, build_ui(service), path="/ui", root_path="/ui", css=CSS, head=HEAD, max_file_size="50mb",
                                  footer_links=["api"])
    return app


def main():
    ap = argparse.ArgumentParser(description="Web service: REST API + Gradio UI (thesis section 5.4); the pipeline "
                                             "and the models: configs/service.yaml")
    ap.add_argument("--host", default=os.environ.get("TECHVEC_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("TECHVEC_PORT", "7860")))
    ap.add_argument("--device", "-d", default=os.environ.get("TECHVEC_DEVICE"),
                    help="cuda | cpu (default: TECHVEC_DEVICE, else cuda if available)")
    ap.add_argument("--no_ui", action="store_true", help="API only")
    a = ap.parse_args()
    import uvicorn
    svc = Service(a.device)             # load the models before accepting requests
    inf = svc.cfg.inference
    print(f"models: {inf.udf} / {inf.ndc}, text model {svc.udf_text}, on {svc.device}")
    uvicorn.run(create_app(svc, ui=not a.no_ui), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
