from pydantic import BaseModel, Field
from typing import List, Optional


class AcousticAssessment(BaseModel):
    predicted_class: str = Field(..., description="'normal' or 'pathological'")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    pathological_probability: float = Field(..., ge=0.0, le=1.0)
    detected_features: List[str] = Field(default_factory=list)


class ClinicalRecommendation(BaseModel):
    suspected_condition: str
    urgency_level: str = Field(..., description="LOW, MODERATE, HIGH, CRITICAL")
    esc_guideline_citations: List[str] = Field(default_factory=list)
    suggested_exams: List[str] = Field(default_factory=list)
    rationale: str


class AuditReport(BaseModel):
    is_safe: bool = Field(..., description="True if no clinical hallucination or contradiction")
    contradiction_detected: bool = False
    audit_notes: str
    approved_for_clinician: bool
