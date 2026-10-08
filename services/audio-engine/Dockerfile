# Service 3 — audio-engine
# Multi-stage image: Librosa preprocessing + sklearn/ONNX benchmark + ONNX Runtime inference.

FROM python:3.11-slim AS builder

WORKDIR /build

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MODEL_DIR=/build/models \
    MLFLOW_TRACKING_URI=file:/build/mlruns \
    PYTHONPATH=/build

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY src/ ./src/
RUN python -m src.train --sklearn-only --n-per-class 32

# ----------------------------------------------------
FROM python:3.11-slim AS runner

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PATH="/home/appuser/.local/bin:${PATH}" \
    MODEL_DIR=/app/models \
    MODEL_PATH=/app/models/cardio_model.onnx \
    MODEL_META_PATH=/app/models/cardio_model.json \
    TARGET_SR=2000 \
    WINDOW_SECONDS=2

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1001 appuser \
    && mkdir -p /app/models

COPY --from=builder /root/.local /home/appuser/.local
COPY --chown=appuser:appuser src/ ./src/
COPY --from=builder --chown=appuser:appuser /build/models/ ./models/

USER appuser

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8001/health')" || exit 1

CMD ["uvicorn", "src.inference_server:app", "--host", "0.0.0.0", "--port", "8001"]
