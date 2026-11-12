import logging
import os
import re
import time
import uuid
import httpx
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, status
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
        instrument_app,
    )

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s]: %(message)s"
)
logger = logging.getLogger("api-gateway")

app = FastAPI(
    title="CardioAgent-Ops API Gateway",
    description="Central entry point for Cardio-Acoustic Analysis & Decision Support",
    version="1.0.0"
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
AUDIO_ENGINE_URL = os.getenv("AUDIO_ENGINE_URL", "").rstrip("/")
ORCHESTRATOR_URL = os.getenv("ORCHESTRATOR_URL", "http://localhost:8002").rstrip("/")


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
async def analyze_pcg(file: UploadFile = File(...)):
    """Primary endpoint for cardio-acoustic PCG analysis."""
    started = time.perf_counter()
    filename = file.filename or "unknown.wav"
    contents = await file.read()

    try:
        validate_wav_payload(filename, contents)
    except HTTPException:
        GATEWAY_ANALYSES.labels(status="rejected").inc()
        raise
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
            sampling_rate_target_hz=2000,
            message="WAV validated and saved. Configure AUDIO_ENGINE_URL to run model inference.",
            details={"stored_filename": stored_filename, "storage_path": str(UPLOAD_DIR / stored_filename)},
        )

    timeout = httpx.Timeout(120.0, connect=10.0)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            audio_response = await client.post(
                f"{AUDIO_ENGINE_URL}/analyze",
                files={"file": (filename, contents, "audio/wav")},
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
    explanation = None
    explanation_status = "not_configured"
    rag_status = "not_configured"
    citations = []
    agent_chain: list[str] = []
    graph_mode = "unavailable"
    audit_status = "not_run"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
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
        sampling_rate_target_hz=2000,
        message="Audio model inference completed. The explanation is generated from the model result when the Groq LLM is available.",
        details={
            "pipeline": ["audio-engine", "rag-engine", "agent-orchestrator", "groq-llm"],
            "graph_mode": graph_mode,
            "agents": agent_chain,
            "audit_status": audit_status,
            "stored_filename": stored_filename,
            "storage_path": str(UPLOAD_DIR / stored_filename),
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
    contents = await file.read()

    # Note: legacy check for extension
    if not filename.lower().endswith('.wav'):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .wav audio files are allowed!"
        )

    file_size = len(contents)
    if file_size > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024*1024)}MB."
        )
    if file_size == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="The uploaded .wav audio file is empty (0 bytes).")
    save_wav_upload(filename, contents)
    logger.info(f"[API-GATEWAY] (Legacy endpoint) Received .WAV File: -> {filename} <- ({file_size} bytes)")

    return LegacyGatewayResponse(
        gateway="api-gateway",
        status="Success",
        receivedWavFile=filename,
        sizeBytes=file_size
    )
