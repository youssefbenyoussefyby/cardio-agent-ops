import io
from fastapi import status


def test_health_check(client):
    """Verifies that the health check endpoint returns 200 and correct status."""
    response = client.get("/health")
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "api-gateway"
    assert "version" in data


def test_analyze_pcg_valid_wav(client, valid_wav_bytes):
    """Verifies that a valid .wav heart sound upload is accepted and parsed."""
    file_payload = {
        "file": ("normal_s1_s2.wav", io.BytesIO(valid_wav_bytes), "audio/wav")
    }
    response = client.post("/analyze_pcg", files=file_payload)
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["status"] == "received"
    assert data["gateway"] == "api-gateway"
    assert data["filename"] == "normal_s1_s2.wav"
    assert data["file_size_bytes"] == len(valid_wav_bytes)
    assert data["audio_format"] == "WAV"
    assert data["sampling_rate_target_hz"] == 2_000
    assert "details" in data


def test_analyze_pcg_rejects_non_wav_extension(client):
    """Verifies that non-WAV extensions (e.g. .mp3, .txt) are rejected with 400."""
    fake_payload = {
        "file": ("recording.mp3", io.BytesIO(b"fake audio data"), "audio/mpeg")
    }
    response = client.post("/analyze_pcg", files=fake_payload)
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "Only .wav audio files are accepted" in response.json()["detail"]


def test_analyze_pcg_rejects_empty_file(client):
    """Verifies that an empty 0-byte file is rejected with 400."""
    empty_payload = {
        "file": ("empty.wav", io.BytesIO(b""), "audio/wav")
    }
    response = client.post("/analyze_pcg", files=empty_payload)
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "empty" in response.json()["detail"].lower()


def test_analyze_pcg_rejects_corrupted_riff_header(client):
    """Verifies that a file named .wav but lacking RIFF/WAVE header is rejected with 400."""
    corrupted_payload = {
        "file": ("fake_header.wav", io.BytesIO(b"NOT_A_VALID_RIFF_HEADER_1234"), "audio/wav")
    }
    response = client.post("/analyze_pcg", files=corrupted_payload)
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "RIFF/WAVE" in response.json()["detail"]


def test_legacy_upload_wav_endpoint(client, valid_wav_bytes):
    """Verifies backward compatibility with /api/gateway/audio endpoint."""
    file_payload = {
        "file": ("legacy_test.wav", io.BytesIO(valid_wav_bytes), "audio/wav")
    }
    response = client.post("/api/gateway/audio", files=file_payload)
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["gateway"] == "api-gateway"
    assert data["status"] == "Success"
    assert data["receivedWavFile"] == "legacy_test.wav"
    assert data["sizeBytes"] == len(valid_wav_bytes)


def test_legacy_upload_rejects_non_wav(client):
    """Verifies legacy endpoint rejects non-wav extension."""
    file_payload = {
        "file": ("legacy_test.txt", io.BytesIO(b"hello world"), "text/plain")
    }
    response = client.post("/api/gateway/audio", files=file_payload)
    assert response.status_code == status.HTTP_400_BAD_REQUEST


def test_analyze_pcg_forwards_agent_metadata(client, valid_wav_bytes, monkeypatch):
    """The gateway surfaces the LangGraph mode, agent chain and audit verdict."""
    import app.main as gateway

    audio_payload = {
        "predicted_class": "pathological",
        "confidence": 0.674,
        "pathological_probability": 0.674,
        "detected_features": ["low_mfcc0"],
        "algorithm": "svm_rbf",
        "model_sha256": "d58de19afabd8faf",
        "threshold": 0.29,
    }
    orchestrator_payload = {
        "status": "generated",
        "model": "openai/gpt-oss-120b",
        "explanation": "A cautious multi-agent explanation.",
        "rag_status": "retrieved",
        "citations": [
            {
                "title": "Cardiology guideline",
                "source_url": None,
                "version": "2026",
                "page": 1,
                "score": 0.63,
            }
        ],
        "graph_mode": "multi",
        "agents": ["analyst", "cardiologist", "auditor"],
        "audit_status": "approved",
    }

    class _FakeResponse:
        def __init__(self, payload, status_code=200):
            self._payload = payload
            self.status_code = status_code
            self.is_error = status_code >= 400
            self.is_success = status_code < 400
            self.text = ""

        def json(self):
            return self._payload

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, **kwargs):
            if url.endswith("/explain"):
                return _FakeResponse(orchestrator_payload)
            return _FakeResponse(audio_payload)

    monkeypatch.setattr(gateway, "AUDIO_ENGINE_URL", "http://audio-engine:8001")
    monkeypatch.setattr(gateway, "ORCHESTRATOR_URL", "http://agent-orchestrator:8002")
    monkeypatch.setattr(gateway.httpx, "AsyncClient", _FakeAsyncClient)

    response = client.post(
        "/analyze_pcg",
        files={"file": ("pcg.wav", io.BytesIO(valid_wav_bytes), "audio/wav")},
    )

    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["status"] == "analyzed"
    assert data["details"]["graph_mode"] == "multi"
    assert data["details"]["agents"] == ["analyst", "cardiologist", "auditor"]
    assert data["details"]["audit_status"] == "approved"
    assert data["rag_status"] == "retrieved"
    assert data["citations"][0]["title"] == "Cardiology guideline"


def test_prediction_cache_keys_include_audio_and_model_version():
    from app.main import prediction_cache_key

    first = prediction_cache_key(b"same wav", "model-sha-a")
    assert first == prediction_cache_key(b"same wav", "model-sha-a")
    assert first != prediction_cache_key(b"different wav", "model-sha-a")
    assert first != prediction_cache_key(b"same wav", "model-sha-b")


def test_prediction_cache_hit_and_model_version_invalidation(
    client, valid_wav_bytes, monkeypatch
):
    import app.main as gateway

    model_versions = iter([
        {"sha": "model-sha-a", "version": "serving-version-a"},
        {"sha": "model-sha-a", "version": "serving-version-a"},
        {"sha": "model-sha-b", "version": "serving-version-b"},
    ])
    current_model = {"value": None}
    audio_calls = []
    cache_store = {}

    class _FakeCache:
        async def get(self, key):
            return cache_store.get(key)

        async def set(self, key, value, ex=None):
            cache_store[key] = value

    class _FakeResponse:
        def __init__(self, payload, status_code=200):
            self._payload = payload
            self.status_code = status_code
            self.is_error = status_code >= 400
            self.is_success = status_code < 400
            self.text = ""

        def json(self):
            return self._payload

        def raise_for_status(self):
            if self.is_error:
                raise AssertionError("unexpected fake HTTP error")

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, **kwargs):
            assert url.endswith("/model") or "/models/" in url
            current_model["value"] = next(model_versions)
            return _FakeResponse({"onnx_sha256": current_model["value"]["sha"],
                                  "model_version": current_model["value"]["version"]})

        async def post(self, url, **kwargs):
            if url.endswith("/analyze"):
                audio_calls.append(url)
                return _FakeResponse({
                    "predicted_class": "normal",
                    "confidence": 0.9,
                    "pathological_probability": 0.1,
                    "detected_features": [],
                    "algorithm": "svm_rbf",
                    "model_sha256": current_model["value"]["sha"],
                    "threshold": 0.29,
                })
            return _FakeResponse({
                "status": "unavailable",
                "explanation": None,
                "rag_status": "not_configured",
                "citations": [],
                "agents": [],
                "graph_mode": "single",
                "audit_status": "not_run",
            })

    monkeypatch.setattr(gateway, "AUDIO_ENGINE_URL", "http://audio-engine:8001")
    monkeypatch.setattr(gateway, "ORCHESTRATOR_URL", "http://agent-orchestrator:8002")
    monkeypatch.setattr(gateway, "REDIS_URL", "redis://redis:6379/0")
    monkeypatch.setattr(gateway, "get_redis_client", lambda: _FakeCache())
    monkeypatch.setattr(gateway.httpx, "AsyncClient", _FakeAsyncClient)

    def analyze():
        return client.post(
            "/analyze_pcg",
            files={"file": ("pcg.wav", io.BytesIO(valid_wav_bytes), "audio/wav")},
        )

    first = analyze()
    second = analyze()
    third = analyze()
    assert [first.status_code, second.status_code, third.status_code] == [200, 200, 200]
    assert len(audio_calls) == 2  # second call hits; a changed model digest misses


def test_oversized_upload_is_rejected_without_full_buffering(client, valid_wav_bytes, monkeypatch):
    """The capped reader stops one byte past the limit and the gateway answers 413."""
    import app.main as gateway

    monkeypatch.setattr(gateway, "MAX_FILE_SIZE_BYTES", 64)
    big = valid_wav_bytes + b"\x00" * 10_000
    response = client.post(
        "/analyze_pcg", files={"file": ("big.wav", io.BytesIO(big), "audio/wav")}
    )
    assert response.status_code == status.HTTP_413_REQUEST_ENTITY_TOO_LARGE


def test_legacy_upload_rejects_bad_riff_header(client):
    """The legacy endpoint now applies the same RIFF/WAVE header check."""
    response = client.post(
        "/api/gateway/audio",
        files={"file": ("fake.wav", io.BytesIO(b"not really a wav file"), "audio/wav")},
    )
    assert response.status_code == status.HTTP_400_BAD_REQUEST


def test_response_does_not_leak_server_storage_path(client, valid_wav_bytes):
    """Clients receive the stored file name, never the server-side path."""
    response = client.post(
        "/analyze_pcg", files={"file": ("p.wav", io.BytesIO(valid_wav_bytes), "audio/wav")}
    )
    assert response.status_code == status.HTTP_200_OK
    assert "storage_path" not in response.json().get("details", {})


def test_upload_exactly_at_size_limit_is_accepted(client, valid_wav_bytes, monkeypatch):
    """The capped reader must not reject a payload of exactly MAX_FILE_SIZE_BYTES."""
    import app.main as gateway

    monkeypatch.setattr(gateway, "MAX_FILE_SIZE_BYTES", len(valid_wav_bytes))
    response = client.post(
        "/analyze_pcg", files={"file": ("edge.wav", io.BytesIO(valid_wav_bytes), "audio/wav")}
    )
    assert response.status_code == status.HTTP_200_OK
