"""End-to-end pipeline integration tests.

Exercises the full gateway -> audio-engine -> orchestrator flow with mocked
HTTP backends, verifying the response schema, field propagation, and error
handling across the service boundary.
"""
import io
import json
import wave
import pytest
from fastapi import status
from fastapi.testclient import TestClient

import httpx
import app.main as gateway
from app.schemas import PCGAnalysisResponse

MODEL_SHA256 = "d58de19afabd8fafbee57e761c17b09220782b57768e61b87e09aaefa5e64c79"
MODEL_THRESHOLD = 0.29


def _make_acoustic_payload(
    *,
    predicted_class: str = "normal",
    confidence: float = 0.91,
    pathological_probability: float = 0.09,
    detected_features: list[str] | None = None,
    model_sha256: str = MODEL_SHA256,
    threshold: float = MODEL_THRESHOLD,
) -> dict:
    """Create a mock audio-engine AcousticInferenceResponse payload."""
    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "pathological_probability": pathological_probability,
        "detected_features": (
            detected_features if detected_features is not None else ["s1", "s2"]
        ),
        "algorithm": "svm_rbf",
        "model_sha256": model_sha256,
        "threshold": threshold,
        "sampling_rate_hz": 2_000,
        "window_seconds": None,
        "inference_ms": 12.4,
        "preprocessing": {
            "target_sample_rate_hz": 2_000,
            "window_seconds": None,
            "n_mfcc": 13,
            "n_fft": 2048,
            "hop_length": 512,
        },
    }


def _make_orchestrator_payload(
    *,
    predicted_class: str = "normal",
    explanation: str | None = None,
    rag_status: str = "retrieved",
    citations: list[dict] | None = None,
    graph_mode: str = "multi",
    agents: list[str] | None = None,
    audit_status: str = "approved",
) -> dict:
    """Create a mock agent-orchestrator ExplainResponse payload."""
    default_explanation = (
        f"The automated model reported a {predicted_class} heart-sound class. "
        "This is not a medical diagnosis; consult a qualified clinician."
    )
    default_citations = [
        {
            "title": "ESC Valvular Heart Disease Guidelines",
            "source_url": "https://example.org/esc-guidelines.pdf",
            "version": "2026",
            "page": 12,
            "score": 0.87,
        }
    ]
    return {
        "status": "generated",
        "model": "openai/gpt-oss-120b",
        "explanation": explanation or default_explanation,
        "rag_status": rag_status,
        "citations": citations if citations is not None else default_citations,
        "graph_mode": graph_mode,
        "agents": agents if agents is not None else ["analyst", "cardiologist", "auditor"],
        "audit_status": audit_status,
    }


class _FakeResponse:
    """Minimal httpx.Response stand-in matching status/json/text attributes."""

    def __init__(self, payload: dict, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.is_error = status_code >= 400
        self.is_success = status_code < 400
        self.text = json.dumps(payload)

    def json(self) -> dict:
        return self._payload


def _patch_pipeline(
    monkeypatch,
    *,
    audio_response=None,
    orchestrator_response=None,
    audio_exc: Exception | None = None,
    orchestrator_exc: Exception | None = None,
) -> list[dict]:
    """Patch gateway service URLs and httpx.AsyncClient, returning captured requests."""
    requests_log: list[dict] = []

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url: str, **kwargs):
            requests_log.append({"method": "POST", "url": url, "kwargs": kwargs})
            if url.endswith("/analyze"):
                if audio_exc is not None:
                    raise audio_exc
                return audio_response
            if url.endswith("/explain"):
                if orchestrator_exc is not None:
                    raise orchestrator_exc
                return orchestrator_response
            raise AssertionError(f"Unexpected POST URL: {url}")

    monkeypatch.setattr(gateway, "REDIS_URL", "")
    monkeypatch.setattr(gateway, "AUDIO_ENGINE_URL", "http://audio-engine:8001")
    monkeypatch.setattr(gateway, "ORCHESTRATOR_URL", "http://agent-orchestrator:8002")
    monkeypatch.setattr(gateway.httpx, "AsyncClient", _FakeAsyncClient)
    return requests_log


def test_full_pipeline_normal_prediction(
    client: TestClient, valid_wav_bytes: bytes, monkeypatch
):
    """Normal WAV upload flows through audio-engine and orchestrator cleanly."""
    with wave.open(io.BytesIO(valid_wav_bytes), "rb") as wav_in:
        assert wav_in.getframerate() == 2000  # Input rate; gateway target is 44.1 kHz.

    audio_payload = _make_acoustic_payload(
        predicted_class="normal",
        confidence=0.91,
        pathological_probability=0.09,
        detected_features=["s1", "s2"],
    )
    orch_payload = _make_orchestrator_payload(predicted_class="normal")
    requests_log = _patch_pipeline(
        monkeypatch,
        audio_response=_FakeResponse(audio_payload),
        orchestrator_response=_FakeResponse(orch_payload),
    )

    response = client.post(
        "/analyze_pcg",
        files={"file": ("normal_pcg.wav", io.BytesIO(valid_wav_bytes), "audio/wav")},
    )

    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["status"] == "analyzed"
    assert data["gateway"] == "api-gateway"
    assert data["filename"] == "normal_pcg.wav"
    assert data["file_size_bytes"] == len(valid_wav_bytes)
    assert data["audio_format"] == "WAV"
    assert data["sampling_rate_target_hz"] == 2_000
    assert data["acoustic_result"]["predicted_class"] == "normal"
    assert data["acoustic_result"]["pathological_probability"] == pytest.approx(0.09)
    assert data["explanation"] == orch_payload["explanation"]
    assert data["explanation_status"] == "generated"
    assert data["rag_status"] == "retrieved"
    assert len(data["citations"]) == 1
    assert [req["url"] for req in requests_log] == [
        "http://audio-engine:8001/analyze",
        "http://agent-orchestrator:8002/explain",
    ]
    assert requests_log[1]["kwargs"]["json"] == {"acoustic_result": audio_payload}


def test_full_pipeline_pathological_prediction(
    client: TestClient, valid_wav_bytes: bytes, monkeypatch
):
    """Pathological prediction propagates class, probability, and explanation."""
    audio_payload = _make_acoustic_payload(
        predicted_class="pathological",
        confidence=0.78,
        pathological_probability=0.78,
        detected_features=["systolic_murmur_band", "low_mfcc0"],
    )
    orch_payload = _make_orchestrator_payload(predicted_class="pathological")
    _patch_pipeline(
        monkeypatch,
        audio_response=_FakeResponse(audio_payload),
        orchestrator_response=_FakeResponse(orch_payload),
    )

    response = client.post(
        "/analyze_pcg",
        files={"file": ("murmur.wav", io.BytesIO(valid_wav_bytes), "audio/wav")},
    )

    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["status"] == "analyzed"
    assert data["acoustic_result"]["predicted_class"] == "pathological"
    assert data["acoustic_result"]["pathological_probability"] == pytest.approx(0.78)
    assert data["acoustic_result"]["detected_features"] == [
        "systolic_murmur_band",
        "low_mfcc0",
    ]
    assert data["explanation"] == orch_payload["explanation"]
    assert data["explanation_status"] == "generated"
    assert data["details"]["audit_status"] == "approved"


def test_pipeline_orchestrator_unavailable(
    client: TestClient, valid_wav_bytes: bytes, monkeypatch
):
    """If orchestrator fails, gateway still returns the acoustic result cleanly."""
    audio_payload = _make_acoustic_payload(
        predicted_class="pathological",
        confidence=0.674,
        pathological_probability=0.674,
    )
    _patch_pipeline(
        monkeypatch,
        audio_response=_FakeResponse(audio_payload),
        orchestrator_response=_FakeResponse({"detail": "GROQ_API_KEY missing"}, status_code=503),
    )

    resp_503 = client.post(
        "/analyze_pcg",
        files={"file": ("pcg.wav", io.BytesIO(valid_wav_bytes), "audio/wav")},
    )
    assert resp_503.status_code == status.HTTP_200_OK
    data_503 = resp_503.json()
    assert data_503["status"] == "analyzed"
    assert data_503["acoustic_result"] == audio_payload
    assert data_503["explanation"] is None
    assert data_503["explanation_status"] == "unavailable"
    assert data_503["citations"] == []

    # Transport errors (e.g. connection refused) must degrade identically.
    _patch_pipeline(
        monkeypatch,
        audio_response=_FakeResponse(audio_payload),
        orchestrator_exc=httpx.ConnectError("Connection refused"),
    )
    resp_conn = client.post(
        "/analyze_pcg",
        files={"file": ("pcg.wav", io.BytesIO(valid_wav_bytes), "audio/wav")},
    )
    assert resp_conn.status_code == status.HTTP_200_OK
    data_conn = resp_conn.json()
    assert data_conn["acoustic_result"] == audio_payload
    assert data_conn["explanation"] is None
    assert data_conn["explanation_status"] == "unavailable"


def test_pipeline_audio_engine_unavailable(
    client: TestClient, valid_wav_bytes: bytes, monkeypatch
):
    """Audio-engine transport failure returns 502; upstream 503 propagates 503."""
    requests_log = _patch_pipeline(
        monkeypatch,
        audio_exc=httpx.ConnectError("audio-engine unreachable"),
    )
    resp_unavailable = client.post(
        "/analyze_pcg",
        files={"file": ("pcg.wav", io.BytesIO(valid_wav_bytes), "audio/wav")},
    )
    assert resp_unavailable.status_code == status.HTTP_502_BAD_GATEWAY
    assert "Audio engine is unavailable" in resp_unavailable.json()["detail"]
    assert len(requests_log) == 1

    # When audio-engine responds with HTTP 503, gateway propagates status_code=503.
    requests_log_503 = _patch_pipeline(
        monkeypatch,
        audio_response=_FakeResponse({"detail": "ONNX model is not loaded"}, status_code=503),
    )
    resp_503 = client.post(
        "/analyze_pcg",
        files={"file": ("pcg.wav", io.BytesIO(valid_wav_bytes), "audio/wav")},
    )
    assert resp_503.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert len(requests_log_503) == 1


def test_pipeline_response_schema(
    client: TestClient, valid_wav_bytes: bytes, monkeypatch
):
    """Gateway response matches all 13 fields of PCGAnalysisResponse."""
    expected_fields = {
        "status",
        "gateway",
        "filename",
        "file_size_bytes",
        "audio_format",
        "sampling_rate_target_hz",
        "message",
        "details",
        "acoustic_result",
        "explanation",
        "explanation_status",
        "rag_status",
        "citations",
    }
    assert set(PCGAnalysisResponse.model_fields.keys()) == expected_fields

    _patch_pipeline(
        monkeypatch,
        audio_response=_FakeResponse(_make_acoustic_payload()),
        orchestrator_response=_FakeResponse(_make_orchestrator_payload()),
    )

    response = client.post(
        "/analyze_pcg",
        files={"file": ("schema_check.wav", io.BytesIO(valid_wav_bytes), "audio/wav")},
    )

    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert expected_fields.issubset(data.keys())
    validated = PCGAnalysisResponse(**data)
    assert validated.status == "analyzed"
    assert validated.gateway == "api-gateway"
    assert validated.filename == "schema_check.wav"


def test_pipeline_preserves_model_provenance(
    client: TestClient, valid_wav_bytes: bytes, monkeypatch
):
    """model_sha256 and threshold from audio-engine are preserved in the final response."""
    expected_sha = "a1b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0"
    expected_threshold = 0.29
    audio_payload = _make_acoustic_payload(
        predicted_class="pathological",
        confidence=0.674,
        pathological_probability=0.674,
        model_sha256=expected_sha,
        threshold=expected_threshold,
    )
    _patch_pipeline(
        monkeypatch,
        audio_response=_FakeResponse(audio_payload),
        orchestrator_response=_FakeResponse(
            _make_orchestrator_payload(predicted_class="pathological")
        ),
    )

    response = client.post(
        "/analyze_pcg",
        files={"file": ("provenance.wav", io.BytesIO(valid_wav_bytes), "audio/wav")},
    )

    assert response.status_code == status.HTTP_200_OK
    acoustic = response.json()["acoustic_result"]
    assert acoustic["model_sha256"] == expected_sha
    assert acoustic["threshold"] == pytest.approx(expected_threshold)


def test_pipeline_agents_chain(
    client: TestClient, valid_wav_bytes: bytes, monkeypatch
):
    """Multi-agent LangGraph chain and graph metadata propagate into details."""
    expected_agents = ["analyst", "cardiologist", "auditor"]
    _patch_pipeline(
        monkeypatch,
        audio_response=_FakeResponse(_make_acoustic_payload(predicted_class="pathological")),
        orchestrator_response=_FakeResponse(
            _make_orchestrator_payload(
                predicted_class="pathological",
                graph_mode="multi",
                agents=expected_agents,
                audit_status="approved",
            )
        ),
    )

    response = client.post(
        "/analyze_pcg",
        files={"file": ("multi_agent.wav", io.BytesIO(valid_wav_bytes), "audio/wav")},
    )

    assert response.status_code == status.HTTP_200_OK
    details = response.json()["details"]
    assert details["graph_mode"] == "multi"
    assert details["agents"] == expected_agents
    assert details["audit_status"] == "approved"
    assert details["pipeline"] == [
        "audio-engine",
        "rag-engine",
        "agent-orchestrator",
    ]
    assert "explanation_writer" in details


def test_model_list_is_proxied_from_the_audio_engine(monkeypatch):
    """The UI's model list comes from the audio engine, trimmed to display fields."""
    engine_payload = {
        "default_model_variant": "svm_rbf",
        "models": [
            {"model_variant": "resnet18", "algorithm": "resnet18", "input_type": "mel_windows",
             "feature_contract_version": "mel_64x126_2k_v2", "threshold": 0.59,
             "pathological_recall": 0.84, "specificity": 0.87, "feature_names": ["x"] * 3},
            {"model_variant": "svm_rbf", "algorithm": "svm_rbf", "input_type": "mfcc_vector"},
        ],
    }

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url: str, **kwargs):
            assert url == "http://audio-engine:8001/models"
            response = _FakeResponse(engine_payload)
            response.raise_for_status = lambda: None
            return response

    monkeypatch.setattr(gateway, "AUDIO_ENGINE_URL", "http://audio-engine:8001")
    monkeypatch.setattr(gateway.httpx, "AsyncClient", _FakeAsyncClient)
    data = TestClient(gateway.app).get("/api/models").json()
    assert data["default_model_variant"] == "svm_rbf"
    assert [m["model_variant"] for m in data["models"]] == ["resnet18", "svm_rbf"]
    assert "feature_names" not in data["models"][0]
    assert data["models"][0]["input_type"] == "mel_windows"


@pytest.mark.parametrize("variant", ["../etc", "SVM RBF", "x" * 41])
def test_malformed_model_variant_is_rejected_before_inference(monkeypatch, valid_wav_bytes, variant):
    requests_log = _patch_pipeline(monkeypatch)
    response = TestClient(gateway.app).post(
        "/analyze_pcg",
        files={"file": ("beat.wav", io.BytesIO(valid_wav_bytes), "audio/wav")},
        data={"model_variant": variant},
    )
    assert response.status_code in (status.HTTP_400_BAD_REQUEST, status.HTTP_422_UNPROCESSABLE_ENTITY)
    assert requests_log == []
