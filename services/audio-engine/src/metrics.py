"""Prometheus instrumentation for the audio engine.

The audio engine is the only service that touches the deployed ONNX model, so
it publishes the *model identity* (candidate, threshold, sha256) next to the
inference latency. The identity is exported as an Info metric so Grafana can
show which model answered the last requests without scraping /model.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram, Info
from prometheus_fastapi_instrumentator import Instrumentator

REGISTRY = CollectorRegistry()

EXCLUDED_HANDLERS = ["/health", "/ready", "/metrics"]


def instrument_app(app) -> None:
    """Attach the RED metrics middleware and the /metrics endpoint."""
    Instrumentator(
        registry=REGISTRY,
        excluded_handlers=EXCLUDED_HANDLERS,
    ).instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)


MODEL_INFO = Info(
    "cardio_model",
    "Identity of the deployed ONNX model currently served by the audio engine.",
    registry=REGISTRY,
)

ANALYSIS_SECONDS = Histogram(
    "cardio_analysis_seconds",
    "Wall-clock time of one WAV analysis (preprocess + ONNX inference).",
    ["algorithm"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
    registry=REGISTRY,
)

MODEL_INFERENCE_MS = Histogram(
    "cardio_model_inference_ms",
    "Pure ONNX inference time reported by the engine.",
    ["algorithm"],
    buckets=(1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 5000),
    registry=REGISTRY,
)

PREDICTIONS = Counter(
    "cardio_predictions_total",
    "Predictions produced by the deployed model, by class.",
    ["predicted_class", "algorithm"],
    registry=REGISTRY,
)

ANALYSIS_ERRORS = Counter(
    "cardio_analysis_errors_total",
    "Rejected or failed analyses, by reason.",
    ["reason"],
    registry=REGISTRY,
)


def publish_model_info(meta: dict) -> None:
    """Export the served model identity (candidate, threshold, sha256)."""
    MODEL_INFO.info(
        {
            "candidate": str(meta.get("candidate") or "unknown"),
            "algorithm": str(meta.get("algorithm") or "unknown"),
            "threshold": str(meta.get("threshold")),
            "onnx_sha256": str(meta.get("served_onnx_sha256") or meta.get("onnx_sha256") or ""),
            "model_path": str(meta.get("model_path") or ""),
        }
    )
