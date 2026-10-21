"""Tests for the agent-orchestrator Groq explanation service.

The orchestrator's package is named ``src`` just like the audio-engine, so it is
loaded directly from its file path to avoid a sys.path name collision.
"""

import importlib.util
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
GRAPH_PATH = ROOT / "services" / "agent-orchestrator" / "src" / "graph.py"

SAMPLE_REQUEST = {
    "acoustic_result": {
        "predicted_class": "normal",
        "confidence": 0.92,
        "pathological_probability": 0.08,
        "detected_features": ["s1", "s2"],
        "algorithm": "decision_tree",
        "sampling_rate_hz": 2000,
        "window_seconds": 2.0,
    }
}


def _load_graph(monkeypatch, **env):
    """Import graph.py fresh with the given environment applied."""
    for key, value in env.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    spec = importlib.util.spec_from_file_location("orchestrator_graph", GRAPH_PATH)
    module = importlib.util.module_from_spec(spec)
    # Register before exec so FastAPI/pydantic can resolve the module's
    # forward references (graph.py uses `from __future__ import annotations`).
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_health_does_not_require_api_key(monkeypatch):
    """Health must report ready even before a key is configured (CI/startup)."""
    graph = _load_graph(monkeypatch, GROQ_API_KEY="")
    client = TestClient(graph.app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "agent-orchestrator"
    assert data["provider"] == "groq"
    assert data["llm_configured"] == "false"


def test_explain_without_key_returns_503(monkeypatch):
    """A missing key fails gracefully so the gateway can degrade cleanly."""
    graph = _load_graph(monkeypatch, GROQ_API_KEY="")
    client = TestClient(graph.app)
    response = client.post("/explain", json=SAMPLE_REQUEST)
    assert response.status_code == 503


def test_explain_success_with_mocked_groq(monkeypatch):
    """A configured key routes through the Groq chat-completions contract."""
    graph = _load_graph(monkeypatch, GROQ_API_KEY="test-key", GROQ_MODEL="llama-3.3-70b-versatile")

    class _FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "A cautious explanation."}}]}

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return _FakeResponse()

    monkeypatch.setattr(graph.httpx, "AsyncClient", _FakeAsyncClient)
    client = TestClient(graph.app)
    response = client.post("/explain", json=SAMPLE_REQUEST)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "generated"
    assert data["model"] == "llama-3.3-70b-versatile"
    assert data["explanation"] == "A cautious explanation."
    assert data["rag_status"] == "not_configured"
