"""Prometheus instrumentation for the rag-engine.

The rag-engine owns the guideline corpus, so its metrics describe ingestion
(documents, chunks, index latency) and retrieval (hits per query, latency,
empty results).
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


DOCUMENTS_INGESTED = Counter(
    "cardio_documents_ingested_total",
    "PDF guideline documents accepted by the rag-engine.",
    registry=REGISTRY,
)

CHUNKS_INDEXED = Counter(
    "cardio_chunks_indexed_total",
    "Chunks written to the Qdrant collection.",
    registry=REGISTRY,
)

INGEST_SECONDS = Histogram(
    "cardio_ingest_seconds",
    "Time to parse, chunk and index one PDF guideline.",
    buckets=(0.25, 0.5, 1, 2, 5, 10, 30, 60, 120),
    registry=REGISTRY,
)

RETRIEVALS = Counter(
    "cardio_retrievals_total",
    "Retrieval queries by outcome (retrieved / no_results / unavailable).",
    ["status"],
    registry=REGISTRY,
)

RETRIEVAL_SECONDS = Histogram(
    "cardio_retrieval_seconds",
    "Time of one guideline retrieval (embed + Qdrant search).",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
    registry=REGISTRY,
)

RETRIEVED_PASSAGES = Histogram(
    "cardio_retrieved_passages",
    "Number of passages returned per retrieval query.",
    buckets=(0, 1, 2, 3, 5, 8, 10, 20),
    registry=REGISTRY,
)
