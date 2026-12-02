"""Redis prediction cache unit tests.

Tests the cache layer in the API gateway: key derivation, TTL, model version
isolation, and graceful degradation when Redis is unavailable.
"""
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import httpx
from fastapi import status
from fastapi.testclient import TestClient

import app.main as gateway
from app.main import prediction_cache_key

# Tests must NOT require a running Redis server.

GATEWAY_APP_DIR = (
    Path(__file__).resolve().parent.parent / "services" / "api-gateway" / "app"
)
SAMPLE_MODEL_SHA = "d58de19afabd8fafbee57e761c17b09220782b57768e61b87e09aaefa5e64c79"
SAMPLE_MODEL_VERSION = "tp3_svm_c2-v1"


def _sample_model_info(
    onnx_sha256: str = SAMPLE_MODEL_SHA,
    model_version: str = SAMPLE_MODEL_VERSION,
) -> dict:
    """Return a valid audio-engine /model payload."""
    return {
        "algorithm": "svm_rbf",
        "input_type": "mfcc_vector",
        "n_features": 29,
        "class_names": ["normal", "pathological"],
        "candidate": "tp3_svm_c2",
        "threshold": 0.29,
        "onnx_sha256": onnx_sha256,
        "model_version": model_version,
        "model_path": "models/cardio_model_26.onnx",
    }


def _sample_acoustic_result(
    predicted_class: str = "normal",
    model_sha256: str = SAMPLE_MODEL_SHA,
) -> dict:
    """Return a valid audio-engine /analyze payload."""
    prob = 0.12 if predicted_class == "normal" else 0.76
    return {
        "predicted_class": predicted_class,
        "confidence": 0.88 if predicted_class == "normal" else 0.76,
        "pathological_probability": prob,
        "detected_features": ["s1", "s2"] if predicted_class == "normal" else ["low_mfcc0"],
        "algorithm": "svm_rbf",
        "model_sha256": model_sha256,
        "threshold": 0.29,
        "sampling_rate_hz": 2_000,
        "window_seconds": None,
        "inference_ms": 11.5,
        "preprocessing": {"target_sample_rate_hz": 2_000, "window_seconds": None},
    }


def _sample_orchestrator_result() -> dict:
    """Return a valid agent-orchestrator /explain payload."""
    return {
        "status": "generated",
        "model": "openai/gpt-oss-120b",
        "explanation": (
            "The automated acoustic screening returned a prediction. "
            "This is not a medical diagnosis; consult a clinician."
        ),
        "rag_status": "no_results",
        "citations": [],
        "graph_mode": "multi",
        "agents": ["analyst", "cardiologist", "auditor"],
        "audit_status": "approved",
    }


class _FakeResponse:
    """Minimal httpx.Response stand-in for gateway unit tests."""

    def __init__(self, payload: dict, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.is_error = status_code >= 400
        self.is_success = status_code < 400
        self.text = json.dumps(payload)

    def json(self) -> dict:
        return self._payload

    def raise_for_status(self) -> None:
        if self.is_error:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=httpx.Request("GET", "http://mock-service"),
                response=httpx.Response(self.status_code),
            )


class _MemoryRedis:
    """In-memory async Redis stand-in that records cache reads and TTL writes."""

    def __init__(self):
        self.store: dict[str, str] = {}
        self.set_calls: list[dict] = []

    async def get(self, key: str):
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None):
        self.store[key] = value
        self.set_calls.append({"key": key, "value": value, "ex": ex})
        return True


def _patch_downstream_http(
    monkeypatch,
    *,
    model_payload: dict | None = None,
    audio_payload: dict | None = None,
    orchestrator_payload: dict | None = None,
) -> list[tuple[str, str]]:
    """Patch gateway URLs and httpx.AsyncClient, returning recorded (method, url) calls."""
    calls: list[tuple[str, str]] = []
    resolved_model = model_payload or _sample_model_info()
    resolved_audio = audio_payload or _sample_acoustic_result()
    resolved_orch = orchestrator_payload or _sample_orchestrator_result()

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url: str, **kwargs):
            calls.append(("GET", url))
            # The gateway asks for the selected variant (/models/<name>);
            # /model is the legacy default-model route.
            if url.endswith("/model") or "/models/" in url:
                return _FakeResponse(resolved_model)
            raise AssertionError(f"Unexpected GET URL: {url}")

        async def post(self, url: str, **kwargs):
            calls.append(("POST", url))
            if url.endswith("/analyze"):
                return _FakeResponse(resolved_audio)
            if url.endswith("/explain"):
                return _FakeResponse(resolved_orch)
            raise AssertionError(f"Unexpected POST URL: {url}")

    monkeypatch.setattr(gateway, "AUDIO_ENGINE_URL", "http://audio-engine:8001")
    monkeypatch.setattr(gateway, "ORCHESTRATOR_URL", "http://agent-orchestrator:8002")
    monkeypatch.setattr(gateway.httpx, "AsyncClient", _FakeAsyncClient)
    return calls


def _load_isolated_gateway_module(monkeypatch, **env_vars):
    """Load app/main.py in isolation so env-var defaults can be tested safely."""
    for key, value in env_vars.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)

    saved_modules = {
        name: sys.modules.get(name)
        for name in ("app.metrics", "app.schemas", "app.main")
    }
    try:
        metrics_spec = importlib.util.spec_from_file_location(
            "app.metrics", GATEWAY_APP_DIR / "metrics.py"
        )
        metrics_mod = importlib.util.module_from_spec(metrics_spec)
        sys.modules["app.metrics"] = metrics_mod
        metrics_spec.loader.exec_module(metrics_mod)

        schemas_spec = importlib.util.spec_from_file_location(
            "app.schemas", GATEWAY_APP_DIR / "schemas.py"
        )
        schemas_mod = importlib.util.module_from_spec(schemas_spec)
        sys.modules["app.schemas"] = schemas_mod
        schemas_spec.loader.exec_module(schemas_mod)

        main_spec = importlib.util.spec_from_file_location(
            "_isolated_gateway_main", GATEWAY_APP_DIR / "main.py"
        )
        main_mod = importlib.util.module_from_spec(main_spec)
        sys.modules["_isolated_gateway_main"] = main_mod
        main_spec.loader.exec_module(main_mod)
        return main_mod
    finally:
        sys.modules.pop("_isolated_gateway_main", None)
        for name, mod in saved_modules.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


def _upload_wav(client: TestClient, wav_bytes: bytes, filename: str = "pcg.wav"):
    """Post a WAV upload to the gateway /analyze_pcg endpoint."""
    return client.post(
        "/analyze_pcg",
        files={"file": (filename, io.BytesIO(wav_bytes), "audio/wav")},
    )


def test_cache_key_deterministic():
    """Same audio bytes and model version must always derive the same cache key."""
    audio = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00pcg-sample"
    first = prediction_cache_key(audio, "model-v1")
    second = prediction_cache_key(audio, "model-v1")
    assert first == second


def test_cache_key_changes_with_audio():
    """Different audio payloads must produce distinct cache keys."""
    key_a = prediction_cache_key(b"pcg-recording-alpha", "model-v1")
    key_b = prediction_cache_key(b"pcg-recording-beta", "model-v1")
    assert key_a != key_b


def test_cache_key_changes_with_model_version():
    """Different served model versions must isolate cached predictions."""
    audio = b"identical-pcg-recording"
    key_v1 = prediction_cache_key(audio, "serving-contract-v1")
    key_v2 = prediction_cache_key(audio, "serving-contract-v2")
    assert key_v1 != key_v2


def test_cache_key_format():
    """Cache key must follow cardio:prediction:v1:<audio_sha256>:<version_sha256>."""
    audio = b"sample-pcg-payload"
    version = "tp3_svm_c2-2026"
    key = prediction_cache_key(audio, version)

    assert key.startswith("cardio:prediction:v1:")
    parts = key.split(":")
    assert len(parts) == 5
    assert parts[:3] == ["cardio", "prediction", "v1"]

    expected_audio_hash = hashlib.sha256(audio).hexdigest()
    expected_version_hash = hashlib.sha256(version.encode("utf-8")).hexdigest()
    assert parts[3] == expected_audio_hash
    assert parts[4] == expected_version_hash
    assert len(parts[3]) == 64
    assert len(parts[4]) == 64


def test_gateway_works_without_redis(
    client: TestClient, valid_wav_bytes: bytes, monkeypatch
):
    """When REDIS_URL is empty, the gateway returns results without caching."""
    monkeypatch.setattr(gateway, "REDIS_URL", "")
    monkeypatch.setattr(gateway, "_redis_client", None)
    assert gateway.get_redis_client() is None

    def _fail_if_called():
        raise AssertionError("get_redis_client should not be called when REDIS_URL is empty")

    monkeypatch.setattr(gateway, "get_redis_client", _fail_if_called)
    http_calls = _patch_downstream_http(monkeypatch)

    first = _upload_wav(client, valid_wav_bytes)
    second = _upload_wav(client, valid_wav_bytes)

    assert first.status_code == status.HTTP_200_OK
    assert second.status_code == status.HTTP_200_OK
    assert first.json()["status"] == "analyzed"
    assert second.json()["status"] == "analyzed"
    assert first.json()["acoustic_result"]["predicted_class"] == "normal"

    get_calls = [url for method, url in http_calls if method == "GET"]
    analyze_calls = [url for method, url in http_calls if url.endswith("/analyze")]
    assert get_calls == []
    assert len(analyze_calls) == 2


def test_cache_graceful_degradation_on_redis_error(
    client: TestClient, valid_wav_bytes: bytes, monkeypatch
):
    """ConnectionError from the Redis client must not break the prediction pipeline."""

    class _FailingReadRedis:
        async def get(self, key: str):
            raise ConnectionError("Redis connection refused during get")

        async def set(self, key: str, value: str, ex: int | None = None):
            raise ConnectionError("Redis connection refused during set")

    class _FailingWriteRedis:
        async def get(self, key: str):
            return None

        async def set(self, key: str, value: str, ex: int | None = None):
            raise ConnectionError("Redis connection refused during set")

    monkeypatch.setattr(gateway, "REDIS_URL", "redis://redis:6379/0")
    _patch_downstream_http(
        monkeypatch,
        audio_payload=_sample_acoustic_result(predicted_class="pathological"),
    )

    # Read failure falls back cleanly to audio-engine + orchestrator.
    monkeypatch.setattr(gateway, "get_redis_client", lambda: _FailingReadRedis())
    read_err_resp = _upload_wav(client, valid_wav_bytes)
    assert read_err_resp.status_code == status.HTTP_200_OK
    read_data = read_err_resp.json()
    assert read_data["status"] == "analyzed"
    assert read_data["acoustic_result"]["predicted_class"] == "pathological"
    assert read_data["explanation_status"] == "generated"

    # Write failure after a cache miss also still returns the model result.
    monkeypatch.setattr(gateway, "get_redis_client", lambda: _FailingWriteRedis())
    write_err_resp = _upload_wav(client, valid_wav_bytes)
    assert write_err_resp.status_code == status.HTTP_200_OK
    write_data = write_err_resp.json()
    assert write_data["status"] == "analyzed"
    assert write_data["acoustic_result"]["predicted_class"] == "pathological"
    assert write_data["explanation_status"] == "generated"


def test_cache_ttl_is_configurable(
    client: TestClient, valid_wav_bytes: bytes, monkeypatch
):
    """REDIS_CACHE_TTL_SECONDS env var configures TTL and passes it as ex= to Redis."""
    default_mod = _load_isolated_gateway_module(
        monkeypatch, REDIS_CACHE_TTL_SECONDS=None
    )
    assert default_mod.REDIS_CACHE_TTL_SECONDS == 3600

    custom_mod = _load_isolated_gateway_module(
        monkeypatch, REDIS_CACHE_TTL_SECONDS="120"
    )
    assert custom_mod.REDIS_CACHE_TTL_SECONDS == 120

    clamped_mod = _load_isolated_gateway_module(
        monkeypatch, REDIS_CACHE_TTL_SECONDS="0"
    )
    assert clamped_mod.REDIS_CACHE_TTL_SECONDS == 1

    fake_redis = _MemoryRedis()
    monkeypatch.setattr(gateway, "REDIS_URL", "redis://redis:6379/0")
    monkeypatch.setattr(gateway, "REDIS_CACHE_TTL_SECONDS", custom_mod.REDIS_CACHE_TTL_SECONDS)
    monkeypatch.setattr(gateway, "get_redis_client", lambda: fake_redis)
    _patch_downstream_http(monkeypatch)

    response = _upload_wav(client, valid_wav_bytes)
    assert response.status_code == status.HTTP_200_OK
    assert len(fake_redis.set_calls) == 1
    assert fake_redis.set_calls[0]["ex"] == 120


def test_cache_stores_serialized_json(
    client: TestClient, valid_wav_bytes: bytes, monkeypatch
):
    """Cached entries must be serialized JSON strings containing the acoustic fields."""
    fake_redis = _MemoryRedis()
    expected_audio = _sample_acoustic_result(
        predicted_class="pathological",
        model_sha256=SAMPLE_MODEL_SHA,
    )
    monkeypatch.setattr(gateway, "REDIS_URL", "redis://redis:6379/0")
    monkeypatch.setattr(gateway, "get_redis_client", lambda: fake_redis)
    _patch_downstream_http(
        monkeypatch,
        model_payload=_sample_model_info(
            onnx_sha256=SAMPLE_MODEL_SHA,
            model_version=SAMPLE_MODEL_VERSION,
        ),
        audio_payload=expected_audio,
    )

    response = _upload_wav(client, valid_wav_bytes)
    assert response.status_code == status.HTTP_200_OK

    expected_key = prediction_cache_key(valid_wav_bytes, SAMPLE_MODEL_VERSION)
    assert expected_key in fake_redis.store

    raw_cached = fake_redis.store[expected_key]
    assert isinstance(raw_cached, str)
    parsed = json.loads(raw_cached)
    assert isinstance(parsed, dict)
    for field in (
        "predicted_class",
        "confidence",
        "pathological_probability",
        "detected_features",
        "algorithm",
        "model_sha256",
        "threshold",
    ):
        assert field in parsed
    assert parsed == expected_audio
