# syntax=docker/dockerfile:1

# Imagen de análisis. Torch no está en el lock: se instala desde el índice
# de CPU o desde las ruedas cu12x (ARG TORCH_INDEX). El target por defecto
# al final del archivo es runtime-cpu.

ARG PYTHON_IMAGE=python:3.12-slim

FROM ${PYTHON_IMAGE} AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:${PATH}" \
    TVMA_RUNS_DIR=/data/salidas \
    TORCH_HOME=/cache/torch \
    HF_HOME=/cache/huggingface \
    HUGGINGFACE_HUB_CACHE=/cache/huggingface \
    MODEL_CACHE_DIR=/cache/roboflow

WORKDIR /app

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update \
    && apt-get install -y --no-install-recommends \
      ca-certificates \
      ffmpeg \
      fonts-dejavu-core \
      libgomp1 \
    && if apt-cache show libglib2.0-0 >/dev/null 2>&1; then \
         apt-get install -y --no-install-recommends libglib2.0-0; \
       else \
         apt-get install -y --no-install-recommends libglib2.0-0t64; \
       fi

RUN groupadd --system --gid 1001 app \
    && useradd --system --uid 1001 --gid 1001 --create-home --home-dir /home/app --shell /usr/sbin/nologin app \
    && mkdir -p /cache/torch /cache/huggingface /cache/roboflow /data/videos /data/salidas \
    && chown -R 1001:1001 /cache /data /home/app \
    && chmod 1777 /cache /data/salidas

COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

FROM base AS deps-cpu

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

COPY pyproject.toml uv.lock README.md /app/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra youtube
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /app/.venv/bin/python --index-url "${TORCH_INDEX}" torch

FROM base AS deps-gpu

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126

COPY pyproject.toml uv.lock README.md /app/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra youtube
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /app/.venv/bin/python --index-url "${TORCH_INDEX}" torch

FROM deps-gpu AS runtime-gpu

COPY pyproject.toml uv.lock README.md /app/
COPY --link --chown=1001:1001 src /app/src
COPY --link --chown=1001:1001 configs /app/configs
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /app/.venv/bin/python --no-deps /app

ENV HOME=/home/app
USER 1001:1001

LABEL org.opencontainers.image.source="https://github.com/mrturizo/tv_match_analysis_tennis" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.title="tv-match-analysis-tennis" \
      org.opencontainers.image.description="TV tennis match analysis (GPU wheels)"

ENTRYPOINT ["python", "-m", "tv_match_analysis_tennis"]
CMD ["doctor"]

FROM deps-cpu AS runtime-cpu

COPY pyproject.toml uv.lock README.md /app/
COPY --link --chown=1001:1001 src /app/src
COPY --link --chown=1001:1001 configs /app/configs
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /app/.venv/bin/python --no-deps /app

ENV HOME=/home/app
USER 1001:1001

LABEL org.opencontainers.image.source="https://github.com/mrturizo/tv_match_analysis_tennis" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.title="tv-match-analysis-tennis" \
      org.opencontainers.image.description="TV tennis match analysis (CPU wheels)"

ENTRYPOINT ["python", "-m", "tv_match_analysis_tennis"]
CMD ["doctor"]
