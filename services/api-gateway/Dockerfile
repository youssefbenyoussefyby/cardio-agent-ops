# ----------------------------------------------------
# Stage 1: Build Dependencies
# ----------------------------------------------------
FROM python:3.11-slim AS builder

WORKDIR /build

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Retries + a long timeout: a flaky PyPI connection must not fail the build.
RUN pip install --no-cache-dir --timeout 120 --retries 10 --user -r requirements.txt

# ----------------------------------------------------
# Stage 2: Production Container (Non-Root User)
# ----------------------------------------------------
FROM python:3.11-slim AS runner

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app" \
    PATH="/home/appuser/.local/bin:${PATH}" \
    UPLOAD_DIR="/data/uploads"

# Security: non-root user
RUN useradd -m -u 1001 appuser && mkdir -p /data/uploads && chown -R appuser:appuser /data/uploads
USER appuser

# Copy installed Python packages
COPY --chown=appuser:appuser --from=builder /root/.local /home/appuser/.local

# Copy application source code
COPY --chown=appuser:appuser app/ ./app/
COPY --chown=appuser:appuser screens/ ./screens/
COPY --chown=appuser:appuser static/ ./static/

EXPOSE 8000

# Docker healthcheck
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
