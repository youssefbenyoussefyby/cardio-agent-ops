"""Prometheus instrumentation for the API gateway.

The gateway is the public edge of CardioAgent-Ops, so its metrics answer the
questions an operator actually asks: how many uploads came in, how long did
the full pipeline take, and did the clinical explanation pass the auditor
guardrails?

Every service owns a *private* ``CollectorRegistry`` instead of the global
default one. That keeps ``prometheus_client`` from raising "Duplicated
timeseries in CollectorRegistry" when several services are imported into the
same interpreter (the pytest suite loads the gateway, the rag-engine and the
orchestrator that way).
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

REGISTRY = CollectorRegistry()

# Probes and static assets would drown the signal, so they are not timed.
EXCLUDED_HANDLERS = ["/health", "/ready", "/metrics", "/static.*"]


def instrument_app(app) -> None:
    """Attach the RED metrics middleware and the /metrics endpoint."""
    Instrumentator(
        registry=REGISTRY,
        excluded_handlers=EXCLUDED_HANDLERS,
    ).instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)


GATEWAY_ANALYSES = Counter(
    "cardio_gateway_analyses_total",
    "Uploads processed by the gateway, by terminal status.",
    ["status"],
    registry=REGISTRY,
)

GATEWAY_PIPELINE_SECONDS = Histogram(
    "cardio_gateway_pipeline_seconds",
    "Wall-clock time of one gateway upload (audio engine + orchestrator).",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120),
    registry=REGISTRY,
)

GATEWAY_EXPLANATIONS = Counter(
    "cardio_gateway_explanations_total",
    "Explanation outcome per gateway request.",
    ["status", "audit_status"],
    registry=REGISTRY,
)

GATEWAY_PREDICTION_CACHE = Counter(
    "cardio_gateway_prediction_cache_total",
    "Audio prediction cache lookups by outcome.",
    ["outcome"],
    registry=REGISTRY,
)
