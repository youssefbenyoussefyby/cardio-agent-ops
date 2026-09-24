import logging
from fastapi import FastAPI, UploadFile, File, HTTPException, status
try:
    from app.schemas import (
        HealthResponse,
        PCGAnalysisResponse,
        LegacyGatewayResponse
    )
except ImportError:
    from .schemas import (
        HealthResponse,
        PCGAnalysisResponse,
        LegacyGatewayResponse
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

# Maximum allowed file size (50MB)
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024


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
    filename = file.filename or "unknown.wav"
    contents = await file.read()

    validate_wav_payload(filename, contents)
    file_size = len(contents)

    logger.info(f"[API-GATEWAY] Validated PCG .WAV file: '{filename}' ({file_size} bytes)")

    return PCGAnalysisResponse(
        status="received",
        gateway="api-gateway",
        filename=filename,
        file_size_bytes=file_size,
        audio_format="WAV",
        sampling_rate_target_hz=2000,
        message="PCG signal validated successfully and queued for audio-engine processing.",
        details={
            "pipeline": ["audio-engine", "agent-orchestrator", "vector-db", "llm-server"],
            "target_downstream_service": "audio-engine:8001"
        }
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
    logger.info(f"[API-GATEWAY] (Legacy endpoint) Received .WAV File: -> {filename} <- ({file_size} bytes)")

    return LegacyGatewayResponse(
        gateway="api-gateway",
        status="Success",
        receivedWavFile=filename,
        sizeBytes=file_size
    )
