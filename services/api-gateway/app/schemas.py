from pydantic import BaseModel, Field
from typing import Optional, Dict, Any


class HealthResponse(BaseModel):
    status: str = Field(default="healthy", description="Health status of the API Gateway")
    service: str = Field(default="api-gateway", description="Service identifier")
    version: str = Field(default="1.0.0", description="API version")


class PCGAnalysisResponse(BaseModel):
    status: str = Field(..., description="Status of the PCG processing request")
    gateway: str = Field(default="api-gateway", description="Originating gateway service")
    filename: str = Field(..., description="Uploaded audio filename")
    file_size_bytes: int = Field(..., description="Size of the audio file in bytes")
    audio_format: str = Field(default="WAV", description="Validated audio container format")
    sampling_rate_target_hz: int = Field(default=44_100, description="Canonical audio-engine preprocessing sample rate")
    message: str = Field(..., description="Informational message or dispatch state")
    details: Optional[Dict[str, Any]] = Field(default=None, description="Diagnostic or routing metadata")
    acoustic_result: Optional[Dict[str, Any]] = None
    explanation: Optional[str] = None
    explanation_status: str = "not_requested"
    rag_status: str = "not_configured"
    citations: list[Dict[str, Any]] = Field(default_factory=list)


class LegacyGatewayResponse(BaseModel):
    gateway: str = "api-gateway"
    status: str = "Success"
    receivedWavFile: str
    sizeBytes: int
