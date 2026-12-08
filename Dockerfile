# techvec web service: REST API + Gradio UI with the model weights inside (thesis section 5.5).
#   scripts/service/build_docker.sh                                  # copies the main S1 model, builds techvec:latest
#   docker run --gpus all -p 7860:7860 techvec               # GPU (NVIDIA Container Toolkit)
#   docker run -p 7860:7860 -e TECHVEC_DEVICE=cpu techvec    # CPU only
# The image version fixes the model version: weights are copied in, /config reports their hashes.
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.1 /uv /bin/uv
# OpenCV runtime libraries
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never

# dependencies first (cached layer), then the code
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-default-groups --group ml --group service
COPY src ./src
RUN uv sync --frozen --no-default-groups --group ml --group service

# UI examples: inputs and saved results (scripts/service/build_ui_examples.py), shown without processing
COPY examples ./examples
COPY configs/service.yaml configs/service.yaml
COPY weights/techvec/udf.pth weights/techvec/udf_text.pth weights/techvec/
COPY weights/deepsketch/ndc_light.pth weights/deepsketch/ndc_light.pth

ENV PATH=/app/.venv/bin:$PATH TECHVEC_HOST=0.0.0.0 TECHVEC_PORT=7860 GRADIO_ANALYTICS_ENABLED=False
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')"
CMD ["techvec", "serve"]
