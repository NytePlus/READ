ARG READ_BASE=docker.v2.aispeech.com/aispeech/pytorch:2.5.1-cuda12.4-cudnn9-runtime
FROM ghcr.io/astral-sh/uv:0.8.15 AS uv
FROM ${READ_BASE}

ARG READ_BACKEND=core
ARG READ_PYPI_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
RUN if [ "$READ_BACKEND" = nemo ]; then \
        apt-get update && \
        apt-get install -y --no-install-recommends build-essential && \
        rm -rf /var/lib/apt/lists/*; \
    fi
COPY --from=uv /uv /usr/local/bin/uv
COPY scripts/requirements-core.txt scripts/requirements-nemo.txt /tmp/read/
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_CONCURRENT_DOWNLOADS=6 UV_HTTP_TIMEOUT=120 uv pip install --system --index-url "$READ_PYPI_INDEX" \
    -r "/tmp/read/requirements-${READ_BACKEND}.txt"

WORKDIR /workspace/READ
ENV PYTHONPATH=/workspace/READ/model/vendor/CosyVoice
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
