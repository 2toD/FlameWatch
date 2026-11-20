FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    YOLO_OFFLINE=true \
    YOLO_AUTOINSTALL=false

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project
COPY src/inference ./src/inference
COPY src/vendor ./src/vendor
COPY config ./config
COPY src/scripts/submit ./src/scripts/submit

# Weights are never baked into the image; mount them at /app/weights.
ENV FLAMEWATCH_CONFIG_DIR=/app/config \
    FLAMEWATCH_WEIGHTS_DIR=/app/weights \
    VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:$PATH"

ENTRYPOINT ["uv", "run", "--no-sync", "python"]
