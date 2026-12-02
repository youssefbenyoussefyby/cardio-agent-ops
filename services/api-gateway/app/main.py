import logging
import os
import re
import time
import uuid
import hashlib
import json
import httpx
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
try:
    from app.schemas import (
        HealthResponse,
        PCGAnalysisResponse,
        LegacyGatewayResponse
    )
    from app.metrics import (
        GATEWAY_ANALYSES,
        GATEWAY_EXPLANATIONS,
        GATEWAY_PIPELINE_SECONDS,
        GATEWAY_PREDICTION_CACHE,
        instrument_app,
    )
except ImportError:
    from .schemas import (
        HealthResponse,
        PCGAnalysisResponse,
        LegacyGatewayResponse
    )
    from .metrics import (
        GATEWAY_ANALYSES,
        GATEWAY_EXPLANATIONS,
        GATEWAY_PIPELINE_SECONDS,
        GATEWAY_PREDICTION_CACHE,
        instrument_app,
    )

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s]: %(message)s"
)
logger = logging.getLogger("api-gateway")

@asynccontextmanager
async def lifespan(_app):
    try:
        yield
    finally:
        global _redis_client
        if _redis_client is not None:
            await _redis_client.aclose()
            _redis_client = None


app = FastAPI(
    title="CardioAgent-Ops API Gateway",
    description="Central entry point for Cardio-Acoustic Analysis & Decision Support",
    version="1.0.0",
    lifespan=lifespan,
)

APP_DIR = Path(__file__).resolve().parent
SCREENS_DIR = APP_DIR.parent / "screens"
STATIC_DIR = APP_DIR.parent / "static"
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/data/uploads"))
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Prometheus: RED metrics per route + the /metrics endpoint scraped by the
# Prometheus container (see docker-compose.yml and docker/prometheus).
instrument_app(app)

# Maximum allowed file size (50MB)
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024
# Audio-engine contract mfcc_mean_std_26_2k_v2 resamples every recording to 2 kHz.
SAMPLING_RATE_TARGET_HZ = 2_000
AUDIO_ENGINE_URL = os.getenv("AUDIO_ENGINE_URL", "").rstrip("/")
ORCHESTRATOR_URL = os.getenv("ORCHESTRATOR_URL", "http://localhost:8002").rstrip("/")
# Covers RAG + up to two LLM calls (draft and one Auditor revision).
ORCHESTRATOR_TIMEOUT_SECONDS = float(os.getenv("ORCHESTRATOR_TIMEOUT_SECONDS", "120"))
REDIS_URL = os.getenv("REDIS_URL", "").strip()
REDIS_CACHE_TTL_SECONDS = max(1, int(os.getenv("REDIS_CACHE_TTL_SECONDS", "3600")))
_redis_client = None


def prediction_cache_key(audio_bytes: bytes, model_version: str) -> str:
    """Return a cache key tied to both the exact recording and served model."""
    audio_hash = hashlib.sha256(audio_bytes).hexdigest()
    version_hash = hashlib.sha256(model_version.encode("utf-8")).hexdigest()
    return f"cardio:prediction:v1:{audio_hash}:{version_hash}"


def get_redis_client():
    """Create one shared async Redis client when caching is configured."""
    global _redis_client
    if not REDIS_URL:
        return None
    if _redis_client is None:
        from redis.asyncio import Redis

        _redis_client = Redis.from_url(
            REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=1.0,
            socket_timeout=1.0,
            health_check_interval=30,
        )
    return _redis_client


@app.get("/", include_in_schema=False)
async def upload_screen():
    """Serve the browser-based WAV upload screen."""
    return FileResponse(SCREENS_DIR / "upload.html")


def save_wav_upload(filename: str, contents: bytes) -> str:
    """Persist an accepted upload using a generated name to avoid path traversal/collisions."""
    safe_filename = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name).strip("._")
    safe_filename = safe_filename or "recording.wav"
    stored_name = f"{uuid.uuid4().hex}_{safe_filename}"
    try:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        (UPLOAD_DIR / stored_name).write_bytes(contents)
    except OSError as exc:
        logger.exception("Unable to persist uploaded WAV file")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The WAV file was validated but could not be saved.",
        ) from exc
    return stored_name


async def read_upload_capped(file: UploadFile) -> bytes:
    """Read an upload in 1 MiB chunks, stopping one byte past the size limit.

    ``await file.read()`` would buffer an arbitrarily large body before the
    size check runs; this keeps memory bounded by ``MAX_FILE_SIZE_BYTES``.
    The returned payload is at most ``MAX_FILE_SIZE_BYTES + 1`` bytes, so the
    existing size validation still reports 413 for oversized uploads.
    """
    chunks: list[bytes] = []
    size = 0
    while size <= MAX_FILE_SIZE_BYTES:
        chunk = await file.read(min(1 << 20, MAX_FILE_SIZE_BYTES + 1 - size))
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
    return b"".join(chunks)


def validate_wav_payload(filename: str, contents: bytes) -> None:
    """Validates audio file extension, non-empty payload, and RIFF/WAVE header."""
    if not filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file extension. Only .wav audio files are accepted."
        )

    file_size = len(contents)
    if file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded .wav audio file is empty (0 bytes)."
        )

    if file_size > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024*1024)}MB."
        )

    # Validate RIFF header magic bytes (RIFF .... WAVE)
    if file_size < 12 or contents[:4] != b"RIFF" or contents[8:12] != b"WAVE":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Malformed audio file. Missing standard RIFF/WAVE header."
        )


MODEL_VARIANT_PATTERN = re.compile(r"[a-z0-9_]{1,40}")


@app.get("/api/models", include_in_schema=True)
async def list_models() -> dict:
    """Variants loaded in the audio engine (benchmark slot + exported candidates)."""
    if not AUDIO_ENGINE_URL:
        return {"default_model_variant": "svm_rbf", "models": []}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(5.0, connect=2.0)) as client:
            response = await client.get(f"{AUDIO_ENGINE_URL}/models")
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="Audio engine is unavailable") from exc
    keep = ("model_variant", "algorithm", "input_type", "feature_contract_version", "threshold",
            "pathological_recall", "specificity", "model_version")
    return {
        "default_model_variant": payload.get("default_model_variant"),
        "models": [{k: m.get(k) for k in keep} for m in payload.get("models", [])],
    }


@app.get("/health", response_model=HealthResponse, status_code=status.HTTP_200_OK)
async def health_check():
    """Health check probe endpoint for Docker and orchestrator."""
    return HealthResponse(
        status="healthy",
        service="api-gateway",
        version="1.0.0"
    )


@app.post(
    "/analyze_pcg",
    response_model=PCGAnalysisResponse,
    status_code=status.HTTP_200_OK,
    summary="Analyze PCG audio signal",
    description="Entrypoint defined in Context.MD. Receives .wav heart sound recordings and forwards to audio-engine and agents."
)
async def analyze_pcg(
    file: UploadFile = File(...),
    model_variant: str = Form("svm_rbf"),
):
    """Primary endpoint for cardio-acoustic PCG analysis."""
    started = time.perf_counter()
    filename = file.filename or "unknown.wav"
    contents = await read_upload_capped(file)

    try:
        validate_wav_payload(filename, contents)
    except HTTPException:
        GATEWAY_ANALYSES.labels(status="rejected").inc()
        raise
    # Shape check only: the audio engine owns the list of loaded variants and
    # rejects unknown names (GET /api/models lists them for the UI).
    if not MODEL_VARIANT_PATTERN.fullmatch(model_variant):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unknown model variant. GET /api/models lists the loaded variants.",
        )
    file_size = len(contents)
    stored_filename = save_wav_upload(filename, contents)

    logger.info(f"[API-GATEWAY] Validated PCG .WAV file: '{filename}' ({file_size} bytes)")

    # Without the downstream URL, keep upload-only mode useful for local UI/layout work.
    # Docker Compose sets this variable and enables actual ONNX inference.
    if not AUDIO_ENGINE_URL:
        GATEWAY_ANALYSES.labels(status="received").inc()
        GATEWAY_PIPELINE_SECONDS.observe(time.perf_counter() - started)
        return PCGAnalysisResponse(
            status="received",
            gateway="api-gateway",
            filename=filename,
            file_size_bytes=file_size,
            audio_format="WAV",
            sampling_rate_target_hz=SAMPLING_RATE_TARGET_HZ,
            message="WAV validated and saved. Configure AUDIO_ENGINE_URL to run model inference.",
            details={"stored_filename": stored_filename},
        )

    timeout = httpx.Timeout(120.0, connect=10.0)
    acoustic_result = None
    cache = None
    cache_key = None
    model_version = None
    cache_outcome = "disabled" if not REDIS_URL else "unavailable"

    if REDIS_URL:
        try:
            cache = get_redis_client()
            async with httpx.AsyncClient(timeout=httpx.Timeout(5.0, connect=2.0)) as client:
                model_response = await client.get(f"{AUDIO_ENGINE_URL}/models/{model_variant}")
            model_response.raise_for_status()
            model_info = model_response.json()
            model_sha256 = str(model_info.get("onnx_sha256") or "").strip()
            model_version = str(model_info.get("model_version") or model_sha256).strip()
            if model_sha256 and model_version:
                cache_key = prediction_cache_key(contents, model_version)
                cached = await cache.get(cache_key)
                if cached:
                    acoustic_result = json.loads(cached)
                    cache_outcome = "hit"
                else:
                    cache_outcome = "miss"
            else:
                cache_outcome = "unavailable"
                logger.warning("Audio engine /model response has no ONNX sha256; bypassing prediction cache")
        except Exception:
            cache = None
            cache_key = None
            cache_outcome = "unavailable"
            logger.warning("Prediction cache lookup failed; continuing without cache", exc_info=True)
    GATEWAY_PREDICTION_CACHE.labels(outcome=cache_outcome).inc()

    if acoustic_result is None:
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                audio_response = await client.post(
                    f"{AUDIO_ENGINE_URL}/analyze",
                    files={"file": (filename, contents, "audio/wav")},
                    data={"model_variant": model_variant},
                )
        except httpx.HTTPError as exc:
            GATEWAY_ANALYSES.labels(status="engine_unavailable").inc()
            GATEWAY_PIPELINE_SECONDS.observe(time.perf_counter() - started)
            logger.exception("Audio engine is unavailable")
            raise HTTPException(status_code=502, detail="Audio engine is unavailable") from exc
        if audio_response.is_error:
            GATEWAY_ANALYSES.labels(status="engine_error").inc()
            GATEWAY_PIPELINE_SECONDS.observe(time.perf_counter() - started)
            raise HTTPException(status_code=audio_response.status_code, detail=audio_response.text)
        acoustic_result = audio_response.json()
        if cache is not None and cache_key is not None:
            result_version = str(acoustic_result.get("model_sha256") or "").strip()
            if result_version == model_sha256:
                try:
                    await cache.set(cache_key, json.dumps(acoustic_result), ex=REDIS_CACHE_TTL_SECONDS)
                except Exception:
                    logger.warning("Prediction cache write failed; returning model result", exc_info=True)
            else:
                logger.warning("Model version changed during inference; prediction was not cached")
    explanation = None
    explanation_status = "not_configured"
    rag_status = "not_configured"
    citations = []
    agent_chain: list[str] = []
    graph_mode = "unavailable"
    audit_status = "not_run"
    writer = None
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(ORCHESTRATOR_TIMEOUT_SECONDS, connect=10.0)
        ) as client:
            explanation_response = await client.post(
                f"{ORCHESTRATOR_URL}/explain", json={"acoustic_result": acoustic_result}
            )
        if explanation_response.is_success:
            explanation_payload = explanation_response.json()
            explanation = explanation_payload.get("explanation")
            explanation_status = explanation_payload.get("status", "generated")
            rag_status = explanation_payload.get("rag_status", "not_configured")
            citations = explanation_payload.get("citations", [])
            agent_chain = explanation_payload.get("agents") or []
            graph_mode = explanation_payload.get("graph_mode", "single")
            audit_status = explanation_payload.get("audit_status", "not_run")
            writer = explanation_payload.get("model")
        else:
            explanation_status = "unavailable"
            logger.warning("Orchestrator returned %s", explanation_response.status_code)
    except httpx.HTTPError:
        explanation_status = "unavailable"
        logger.exception("Orchestrator is unavailable; returning acoustic result only")

    GATEWAY_ANALYSES.labels(status="analyzed").inc()
    GATEWAY_EXPLANATIONS.labels(
        status=explanation_status, audit_status=audit_status
    ).inc()
    GATEWAY_PIPELINE_SECONDS.observe(time.perf_counter() - started)

    return PCGAnalysisResponse(
        status="analyzed",
        gateway="api-gateway",
        filename=filename,
        file_size_bytes=file_size,
        audio_format="WAV",
        sampling_rate_target_hz=SAMPLING_RATE_TARGET_HZ,
        message=(
            "Audio model inference completed. The explanation is written from the model result by the "
            "agent chain (LLM when configured, offline template otherwise) and checked by the Auditor."
        ),
        details={
            "pipeline": ["audio-engine", "rag-engine", "agent-orchestrator"],
            "explanation_writer": writer,
            "model_variant": model_variant,
            "graph_mode": graph_mode,
            "agents": agent_chain,
            "audit_status": audit_status,
            "stored_filename": stored_filename,
        },
        acoustic_result=acoustic_result,
        explanation=explanation,
        explanation_status=explanation_status,
        rag_status=rag_status,
        citations=citations,
    )


@app.post(
    "/api/gateway/audio",
    response_model=LegacyGatewayResponse,
    status_code=status.HTTP_200_OK,
    summary="Legacy / compatibility audio upload endpoint"
)
async def upload_wav_file(file: UploadFile = File(...)):
    """Maintains backward compatibility with earlier prototype."""
    filename = file.filename or ""
    contents = await read_upload_capped(file)
    # Same checks as /analyze_pcg: extension, empty, size, RIFF/WAVE header.
    validate_wav_payload(filename, contents)
    file_size = len(contents)
    save_wav_upload(filename, contents)
    logger.info(f"[API-GATEWAY] (Legacy endpoint) Received .WAV File: -> {filename} <- ({file_size} bytes)")

    return LegacyGatewayResponse(
        gateway="api-gateway",
        status="Success",
        receivedWavFile=filename,
        sizeBytes=file_size
    )
