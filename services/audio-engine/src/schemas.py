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
    model_sha256: Optional[str] = Field(
        default=None, description="sha256 of the ONNX file that produced this prediction"
    )
    threshold: Optional[float] = Field(
        default=None, description="Operating point applied to pathological_probability"
    )
    sampling_rate_hz: int = 44_100
    window_seconds: Optional[float] = None
    inference_ms: float
    preprocessing: Dict[str, Any] = Field(default_factory=dict)


class ModelInfoResponse(BaseModel):
    model_variant: Optional[str] = None
    algorithm: str
    input_type: str
    n_features: Optional[int] = None
    feature_contract_version: Optional[str] = None
    feature_names: List[str] = Field(default_factory=list)
    class_names: List[str]
    candidate: Optional[str] = None
    threshold: Optional[float] = None
    pathological_recall: Optional[float] = None
    pathological_precision: Optional[float] = None
    specificity: Optional[float] = None
    onnx_sha256: Optional[str] = None
    model_version: Optional[str] = None
    preprocessing: Dict[str, Any] = Field(default_factory=dict)
    model_path: str
    notes: Optional[str] = None


class BenchmarkSummaryResponse(BaseModel):
    winner: Optional[str] = None
    selection_metric: str = "recall_pathological"
    results: List[Dict[str, Any]] = Field(default_factory=list)
    exported_onnx: Optional[str] = None
