# Service 3 — audio-engine
# The ONNX model is NOT baked. `cardio/models` is mounted read-only at
# /app/models by docker-compose; the runtime requires the versioned canonical
# 26-feature artifact and will never fall back to the legacy 29-feature model.

FROM python:3.11-slim AS builder

WORKDIR /build

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/build \
    MODEL_DIR=/build/models \
    MLFLOW_TRACKING_URI=file:/build/mlruns

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Retries + a long timeout: a flaky PyPI connection must not fail the build.
RUN pip install --no-cache-dir --timeout 120 --retries 10 --user -r requirements.txt

COPY src/ ./src/
# Intentional: do NOT train a placeholder model here. The versioned canonical
# ONNX and its metadata must be mounted under /app/models. The runtime checks
# the feature contract, input shape, and ONNX SHA-256 before loading it.

FROM python:3.11-slim AS runner

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PATH="/home/appuser/.local/bin:${PATH}" \
    MODEL_DIR=/app/models \
    MODEL_PATH=/app/models/cardio_model_26.onnx \
    MODEL_META_PATH=/app/models/cardio_model_26.json

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1001 appuser \
    && mkdir -p /app/models

COPY --from=builder /root/.local /home/appuser/.local
COPY --chown=appuser:appuser src/ ./src/
RUN chown -R appuser:appuser /app/models

USER appuser

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8001/health')" || exit 1

CMD ["uvicorn", "src.inference_server:app", "--host", "0.0.0.0", "--port", "8001"]
