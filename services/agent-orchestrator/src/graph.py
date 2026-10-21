"""Thin explanation service: ONNX findings in, Groq-hosted LLM wording out.

The orchestrator takes the audio engine's structured output and asks a Groq
(OpenAI-compatible) chat model to turn it into a cautious plain-language
explanation. RAG retrieval and fine-tuned model selection remain intentional
extension points.
"""

from __future__ import annotations

import os
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# Groq exposes an OpenAI-compatible Chat Completions API.
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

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
    # Health must not depend on the external LLM so the container reports ready
    # even before a GROQ_API_KEY is provided.
    return {
        "status": "healthy",
        "service": "agent-orchestrator",
        "provider": "groq",
        "model": GROQ_MODEL,
        "llm_configured": "true" if GROQ_API_KEY else "false",
    }


@app.post("/explain", response_model=ExplainResponse)
async def explain(request: ExplainRequest) -> ExplainResponse:
    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Groq explanation is not configured; set GROQ_API_KEY.",
        )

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
                f"{GROQ_BASE_URL}/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                json={
                    "model": GROQ_MODEL,
                    "stream": False,
                    "temperature": 0.2,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You explain supplied model outputs. Never diagnose or invent evidence.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                },
            )
            response.raise_for_status()
            payload = response.json()
            choices = payload.get("choices") or []
            explanation = (
                choices[0].get("message", {}).get("content", "").strip()
                if choices
                else ""
            )
            if not explanation:
                raise ValueError("Groq returned an empty explanation")
    except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
        raise HTTPException(status_code=503, detail="Groq explanation is unavailable") from exc

    return ExplainResponse(status="generated", model=GROQ_MODEL, explanation=explanation)
