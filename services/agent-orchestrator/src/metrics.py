"""Prometheus instrumentation for the LangGraph orchestrator.

The orchestrator runs three agents (Analyst -> Cardiologist -> Auditor), so
its metrics are the ones the MLflow traces already carry, but live and
aggregatable: audit outcome, how many revision rounds the guardrail loop
needed, which RAG status was seen, and how many guideline citations each
explanation carried.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

REGISTRY = CollectorRegistry()

EXCLUDED_HANDLERS = ["/health", "/ready", "/metrics"]


def instrument_app(app) -> None:
    """Attach the RED metrics middleware and the /metrics endpoint."""
    Instrumentator(
        registry=REGISTRY,
        excluded_handlers=EXCLUDED_HANDLERS,
    ).instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)


GRAPH_RUNS = Counter(
    "cardio_graph_runs_total",
    "Explanation requests by graph mode, outcome and audit status.",
    ["graph_mode", "status", "audit_status"],
    registry=REGISTRY,
)

GRAPH_SECONDS = Histogram(
    "cardio_graph_seconds",
    "End-to-end duration of one explanation request (LangGraph run).",
    ["graph_mode"],
    buckets=(0.5, 1, 2, 5, 10, 20, 30, 60, 120),
    registry=REGISTRY,
)

GRAPH_REVISIONS = Histogram(
    "cardio_graph_revisions",
    "Revision rounds the auditor guardrail loop needed per run.",
    ["graph_mode"],
    buckets=(0, 1, 2, 3, 4, 5),
    registry=REGISTRY,
)

AUDIT_FAILED_CHECKS = Counter(
    "cardio_audit_failed_checks_total",
    "Auditor guardrail failures, by the check that failed.",
    ["check"],
    registry=REGISTRY,
)

RAG_STATUS = Counter(
    "cardio_rag_status_total",
    "Guideline retrieval status seen by the cardiologist agent.",
    ["status"],
    registry=REGISTRY,
)

CITATIONS = Histogram(
    "cardio_citations",
    "Guideline citations attached to each explanation.",
    buckets=(0, 1, 2, 3, 5, 10, 20),
    registry=REGISTRY,
)
