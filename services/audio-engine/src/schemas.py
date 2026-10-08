from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "healthy"
    service: str = "audio-engine"
    version: str = "1.0.0"
    model_loaded: bool = False
    model_algorithm: Optional[str] = None


class AcousticInferenceResponse(BaseModel):
    predicted_class: str = Field(..., description="'normal' or 'pathological'")
    confidence: float = Field(..., ge=0.0, le=1.0)
    pathological_probability: float = Field(..., ge=0.0, le=1.0)
    detected_features: List[str] = Field(default_factory=list)
    algorithm: str
    sampling_rate_hz: int = 2000
    window_seconds: float = 2.0
    inference_ms: float
    preprocessing: Dict[str, Any] = Field(default_factory=dict)


class ModelInfoResponse(BaseModel):
    algorithm: str
    input_type: str
    n_features: Optional[int] = None
    class_names: List[str]
    pathological_recall: Optional[float] = None
    model_path: str
    notes: Optional[str] = None


class BenchmarkSummaryResponse(BaseModel):
    winner: Optional[str] = None
    selection_metric: str = "recall_pathological"
    results: List[Dict[str, Any]] = Field(default_factory=list)
    exported_onnx: Optional[str] = None
