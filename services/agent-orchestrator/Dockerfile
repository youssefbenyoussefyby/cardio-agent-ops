FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
# Retries + a long timeout: a flaky PyPI connection must not fail the build.
RUN pip install --no-cache-dir --timeout 120 --retries 10 -r requirements.txt

COPY src/ ./src/

RUN useradd --create-home --uid 1001 appuser
USER appuser

EXPOSE 8002

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8002/health')" || exit 1

CMD ["python", "-m", "uvicorn", "src.graph:app", "--host", "0.0.0.0", "--port", "8002"]
