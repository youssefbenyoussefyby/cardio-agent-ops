from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel, Field


def _load_metrics_module():
    """Import the sibling ``metrics`` module by file path.

    This service and the audio-engine both use ``src`` as their package name,
    so a plain ``from src.metrics import ...`` can resolve to the *other*
    service when several are loaded in one interpreter (the pytest suite does
    exactly that). Loading by path keeps the wiring unambiguous.
    """
    import importlib.util
    import sys
    from pathlib import Path

    metrics_path = Path(__file__).resolve().parent / "metrics.py"
    spec = importlib.util.spec_from_file_location(
        "cardio_rag_engine_metrics", metrics_path
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_metrics = _load_metrics_module()
DOCUMENTS_INGESTED = _metrics.DOCUMENTS_INGESTED
CHUNKS_INDEXED = _metrics.CHUNKS_INDEXED
INGEST_SECONDS = _metrics.INGEST_SECONDS
RETRIEVALS = _metrics.RETRIEVALS
RETRIEVAL_SECONDS = _metrics.RETRIEVAL_SECONDS
RETRIEVED_PASSAGES = _metrics.RETRIEVED_PASSAGES
instrument_app = _metrics.instrument_app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s]: %(message)s",
)
logger = logging.getLogger("rag-engine")

QDRANT_URL = os.getenv("QDRANT_URL", os.getenv("QDRANT_HOST", "http://localhost:6333"))
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "cardio_guidelines")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_RUNTIME = "fastembed"
EMBEDDING_MODEL_ID = EMBEDDING_MODEL
MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_PDF_PAGES = 500
MAX_EXTRACTED_CHARACTERS = 5_000_000
CHUNK_SIZE = 900
CHUNK_OVERLAP = 120
# Chunks embedded per ONNX call. fastembed's default (256) peaks above the
# container's 1 GB limit on a 70-130 page guideline and the process is killed.
EMBED_BATCH_SIZE = max(1, int(os.getenv("EMBED_BATCH_SIZE", "16")))

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm the embedding model so the first real request is not a cold start.

    Loading FastEmbed can take 30-60 s on a fresh cache. Without this, the
    orchestrator's 30 s retrieval timeout fires on the first request after a
    restart and the response degrades to `rag_status: unavailable`. A failure
    here is logged, not fatal: retrieval retries the load on demand.
    """
    try:
        _get_embedding_model()
        logger.info("Embedding model is warm (%s)", EMBEDDING_MODEL_ID)
    except Exception:
        logger.warning(
            "Embedding model preload failed; it will load on first use",
            exc_info=True,
        )
    yield


app = FastAPI(
    title="CardioAgent-Ops RAG Engine",
    description="PDF guideline ingestion and Qdrant retrieval with local embeddings.",
    version="1.0.0",
    lifespan=lifespan,
)

# Prometheus: RED metrics per route + the /metrics endpoint scraped by the
# Prometheus container (see docker-compose.yml and docker/prometheus).
instrument_app(app)

_embedding_model: Any | None = None
_qdrant_client: Any | None = None


class DocumentIngestResponse(BaseModel):
    status: str
    document_id: str
    pages_indexed: int
    pages_skipped: int = 0
    chunks_indexed: int
    collection: str
    embedding_model: str


class RetrievalRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)


class RetrievedPassage(BaseModel):
    text: str
    title: str
    source_url: str | None = None
    version: str | None = None
    page: int
    score: float


class RetrievalResponse(BaseModel):
    status: str
    results: list[RetrievedPassage]
    collection: str
    embedding_model: str


def _get_embedding_model() -> Any:
    global _embedding_model
    if _embedding_model is None:
        from fastembed import TextEmbedding

        _embedding_model = TextEmbedding(model_name=EMBEDDING_MODEL)
    return _embedding_model


def _get_qdrant_client() -> Any:
    global _qdrant_client
    if _qdrant_client is None:
        from qdrant_client import QdrantClient

        _qdrant_client = QdrantClient(url=QDRANT_URL, timeout=10.0)
    return _qdrant_client


def _qdrant_models() -> Any:
    from qdrant_client import models

    return models


def _search_points(
    client: Any, vector: list[float], query_filter: Any, limit: int
) -> list[Any]:
    """Run a vector search across supported ``qdrant-client`` versions.

    ``qdrant-client`` 1.10 added ``query_points`` and 1.14 removed ``search``,
    so ``>=1.8,<2.0`` can install a client that has only one of the two.
    """
    if hasattr(client, "query_points"):
        response = client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return list(response.points)

    return list(
        client.search(
            collection_name=QDRANT_COLLECTION,
            query_vector=vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
    )


def _track_mlflow(
    operation: str,
    metrics: dict[str, float],
    report: dict[str, Any],
) -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="MLflow tracking is not configured.",
        )

    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("cardio-rag")
        with mlflow.start_run(run_name=operation):
            mlflow.log_params(
                {
                    "operation": operation,
                    "collection": QDRANT_COLLECTION,
                    "embedding_model": EMBEDDING_MODEL,
                    "embedding_runtime": EMBEDDING_RUNTIME,
                    **{key: str(value) for key, value in report.items()},
                }
            )
            mlflow.log_metrics(metrics)
    except Exception as exc:
        logger.exception("MLflow tracking failed for RAG %s", operation)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="MLflow tracking failed; the RAG operation was not confirmed.",
        ) from exc


def _read_pdf_pages(contents: bytes) -> list[str]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(contents), strict=True)
        if reader.is_encrypted:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Encrypted PDFs are not supported.",
            )
        if len(reader.pages) > MAX_PDF_PAGES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"PDF exceeds the {MAX_PDF_PAGES}-page limit.",
            )
        pages: list[str] = []
        total_characters = 0
        for page in reader.pages:
            text = page.extract_text() or ""
            total_characters += len(text)
            if total_characters > MAX_EXTRACTED_CHARACTERS:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail="PDF contains too much extractable text.",
                )
            pages.append(text)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unable to parse uploaded PDF")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Unable to read the uploaded PDF.",
        ) from exc

    if not any(text.strip() for text in pages):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="PDF contains no extractable text; scanned PDFs are not supported.",
        )
    return pages


def _ensure_collection(client: Any, vector_size: int) -> None:
    models = _qdrant_models()
    if client.collection_exists(QDRANT_COLLECTION):
        collection = client.get_collection(QDRANT_COLLECTION)
        configured_size = collection.config.params.vectors.size
        if configured_size != vector_size:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "The existing Qdrant collection has a different embedding "
                    "dimension. Use a new collection or re-create the index."
                ),
            )
        return

    client.create_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE,
        ),
    )


# Guideline PDFs end with reference lists and a member-society appendix and
# start with a table of contents. Their chunks match clinical queries on
# vocabulary alone and crowd out the recommendations, so whole pages are
# skipped. Thresholds were measured on the three indexed ESC guidelines:
# they flag exactly the trailing reference pages, the society list and the
# contents pages, and no kept chunk contains two or more citations.
_CITATION = re.compile(r"\b(?:19|20)\d{2};\s?\d+(?:\(\d+\))?:\s?[a-z]?\d+")  # 2017;38:2739
_SOCIETY = re.compile(r"Society of Cardiology|Cardiac Society|Heart Association|Society of Cardiologists",
                      re.IGNORECASE)
_DOT_LEADER = re.compile(r"\.{6,}")


def _boilerplate_reason(page_text: str) -> str | None:
    """'references', 'society_list' or 'contents' for a non-clinical page, else None."""
    length = max(len(page_text), 1)
    if len(_CITATION.findall(page_text)) * 1000 / length >= 1.5:
        return "references"
    if len(_SOCIETY.findall(page_text)) >= 6:
        return "society_list"
    if len(_DOT_LEADER.findall(page_text)) >= 8:
        return "contents"
    return None


def _chunks_for_pages(pages: list[str]) -> list[dict[str, Any]]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks: list[dict[str, Any]] = []
    for page_number, text in enumerate(pages, start=1):
        if not text.strip() or _boilerplate_reason(text):
            continue
        for chunk in splitter.create_documents([text]):
            chunks.append(
                {
                    "text": chunk.page_content,
                    "page": page_number,
                    "start_index": int(chunk.metadata.get("start_index", 0)),
                }
            )
    return chunks


def _document_key(title: str, source_url: str | None) -> str:
    identity = f"{title.strip().casefold()}\n{(source_url or '').strip()}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


@app.get("/health")
def health() -> dict[str, str]:
    try:
        _get_qdrant_client().get_collections()
    except Exception as exc:
        logger.exception("Qdrant health check failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Qdrant is unavailable.",
        ) from exc
    return {
        "status": "healthy",
        "service": "rag-engine",
        "collection": QDRANT_COLLECTION,
        "embedding_model": EMBEDDING_MODEL_ID,
    }


@app.post(
    "/documents",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_201_CREATED,
)
def ingest_pdf(
    file: UploadFile = File(...),
    title: str = Form(min_length=1, max_length=200),
    source_url: str | None = Form(default=None, max_length=2048),
    version: str | None = Form(default=None, max_length=100),
) -> DocumentIngestResponse:
    started = time.perf_counter()
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF documents are accepted.",
        )

    contents = file.file.read(MAX_PDF_BYTES + 1)
    if len(contents) > MAX_PDF_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"PDF exceeds the {MAX_PDF_BYTES // (1024 * 1024)} MB limit.",
        )
    if not contents.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file does not have a valid PDF header.",
        )
    if source_url and not source_url.startswith(("https://", "http://")):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="source_url must use HTTP or HTTPS.",
        )
    if not title.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="title must not be blank.",
        )

    pages = _read_pdf_pages(contents)
    pages_skipped = sum(1 for page in pages if page.strip() and _boilerplate_reason(page))
    chunks = _chunks_for_pages(pages)
    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="PDF contains no indexable text.",
        )

    try:
        embedder = _get_embedding_model()
        vectors = list(embedder.passage_embed(
            [chunk["text"] for chunk in chunks],
            batch_size=EMBED_BATCH_SIZE,
        ))
        client = _get_qdrant_client()
        vector_size = len(vectors[0])
        _ensure_collection(client, vector_size)

        content_hash = hashlib.sha256(contents).hexdigest()
        document_id = _document_key(title, source_url)
        models = _qdrant_models()
        points = []
        for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
            point_id = uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{document_id}:{content_hash}:{chunk['page']}:{index}",
            )
            points.append(
                models.PointStruct(
                    id=str(point_id),
                    vector=vector.tolist(),
                    payload={
                        "text": chunk["text"],
                        "title": title.strip(),
                        "source_url": source_url,
                        "version": version,
                        "page": chunk["page"],
                        "start_index": chunk["start_index"],
                        "document_id": document_id,
                        "content_hash": content_hash,
                        "embedding_model": EMBEDDING_MODEL_ID,
                    },
                )
            )

        client.upsert(
            collection_name=QDRANT_COLLECTION,
            points=points,
            wait=True,
        )
        client.delete(
            collection_name=QDRANT_COLLECTION,
            points_selector=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    )
                ],
                # Remove every older point of this document: a changed PDF *and*
                # an unchanged PDF re-chunked with different rules (whose
                # stale chunks share the content hash).
                must_not=[models.HasIdCondition(has_id=[point.id for point in points])],
            ),
            wait=True,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("RAG document ingestion failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document ingestion failed; check Qdrant and embedding service readiness.",
        ) from exc

    elapsed_ms = (time.perf_counter() - started) * 1000
    report = {
        "operation": "ingest",
        "pages_indexed": len(pages),
        "pages_skipped_boilerplate": pages_skipped,
        "chunks_indexed": len(chunks),
        "extracted_characters": sum(len(page) for page in pages),
        "elapsed_ms": round(elapsed_ms, 2),
        "embedding_model": EMBEDDING_MODEL_ID,
    }
    _track_mlflow(
        "document-ingestion",
        {
            "pages_indexed": float(len(pages)),
            "chunks_indexed": float(len(chunks)),
            "extracted_characters": float(sum(len(page) for page in pages)),
            "elapsed_ms": elapsed_ms,
        },
        report,
    )
    logger.info(
        "Indexed PDF metadata: pages=%d chunks=%d elapsed_ms=%.2f",
        len(pages),
        len(chunks),
        elapsed_ms,
    )
    DOCUMENTS_INGESTED.inc()
    CHUNKS_INDEXED.inc(len(chunks))
    INGEST_SECONDS.observe(time.perf_counter() - started)
    return DocumentIngestResponse(
        status="indexed",
        document_id=document_id,
        pages_indexed=len(pages),
        pages_skipped=pages_skipped,
        chunks_indexed=len(chunks),
        collection=QDRANT_COLLECTION,
        embedding_model=EMBEDDING_MODEL_ID,
    )


@app.post("/retrieve", response_model=RetrievalResponse)
def retrieve(request: RetrievalRequest) -> RetrievalResponse:
    started = time.perf_counter()
    try:
        client = _get_qdrant_client()
        if not client.collection_exists(QDRANT_COLLECTION):
            results: list[RetrievedPassage] = []
        else:
            embedder = _get_embedding_model()
            query_vector = next(iter(embedder.query_embed(request.query)))
            models = _qdrant_models()
            hits = _search_points(
                client,
                query_vector.tolist(),
                models.Filter(
                    must=[
                        models.FieldCondition(
                            key="embedding_model",
                            match=models.MatchValue(value=EMBEDDING_MODEL_ID),
                        )
                    ]
                ),
                request.top_k,
            )
            results = []
            for hit in hits:
                payload = hit.payload or {}
                results.append(
                    RetrievedPassage(
                        text=str(payload.get("text", "")),
                        title=str(payload.get("title", "Untitled guideline")),
                        source_url=payload.get("source_url"),
                        version=payload.get("version"),
                        page=int(payload.get("page", 1)),
                        score=float(hit.score),
                    )
                )
    except Exception as exc:
        logger.exception("Qdrant retrieval failed")
        RETRIEVALS.labels(status="unavailable").inc()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Guideline retrieval is unavailable.",
        ) from exc

    elapsed_ms = (time.perf_counter() - started) * 1000
    status_value = "retrieved" if results else "no_results"
    best_score = max((result.score for result in results), default=0.0)
    report = {
        "operation": "retrieve",
        "result_count": len(results),
        "best_score": best_score,
        "elapsed_ms": round(elapsed_ms, 2),
        "embedding_model": EMBEDDING_MODEL_ID,
    }
    _track_mlflow(
        "guideline-retrieval",
        {
            "result_count": float(len(results)),
            "best_score": best_score,
            "elapsed_ms": elapsed_ms,
        },
        report,
    )
    RETRIEVALS.labels(status=status_value).inc()
    RETRIEVED_PASSAGES.observe(len(results))
    RETRIEVAL_SECONDS.observe(time.perf_counter() - started)
    return RetrievalResponse(
        status=status_value,
        results=results,
        collection=QDRANT_COLLECTION,
        embedding_model=EMBEDDING_MODEL_ID,
    )
