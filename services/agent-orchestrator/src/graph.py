"""Thin explanation service: ONNX findings in, local Ollama wording out.

RAG retrieval and fine-tuned model selection are intentional extension points.
"""

from __future__ import annotations

import os
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

app = FastAPI(
    title="CardioAgent-Ops Explanation Orchestrator",
    description="Turns the audio engine's structured output into a cautious plain-language explanation.",
    version="1.0.0",
)


class AcousticResult(BaseModel):
    predicted_class: str
    confidence: float = Field(ge=0, le=1)
    pathological_probability: float = Field(ge=0, le=1)
    detected_features: list[str] = Field(default_factory=list)
    algorithm: str
    sampling_rate_hz: int = 2000
    window_seconds: float = 2.0


class ExplainRequest(BaseModel):
    acoustic_result: AcousticResult


class ExplainResponse(BaseModel):
    status: str
    model: str
    explanation: str
    rag_status: str = "not_configured"


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "healthy", "service": "agent-orchestrator"}


@app.post("/explain", response_model=ExplainResponse)
async def explain(request: ExplainRequest) -> ExplainResponse:
    findings: dict[str, Any] = request.acoustic_result.model_dump()
    prompt = (
        "Explain this automated heart-sound model output in clear, cautious language for a patient. "
        "This output is not a medical diagnosis. Do not claim a condition, recommend treatment, "
        "or imply that clinical guidelines were checked. Explain the predicted class and probability, "
        "state that a qualified clinician must interpret the recording, and mention that no guideline "
        "retrieval is configured yet. Do not invent findings beyond the supplied data.\n\n"
        f"Audio model output (JSON): {findings}"
    )
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=5.0)) as client:
            response = await client.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": OLLAMA_MODEL,
                    "stream": False,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You explain supplied model outputs. Never diagnose or invent evidence.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "options": {"temperature": 0.2},
                },
            )
            response.raise_for_status()
            payload = response.json()
            explanation = payload.get("message", {}).get("content", "").strip()
            if not explanation:
                raise ValueError("Ollama returned an empty explanation")
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="Local Ollama explanation is unavailable") from exc

    return ExplainResponse(status="generated", model=OLLAMA_MODEL, explanation=explanation)
