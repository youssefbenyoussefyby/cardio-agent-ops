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
    assert data["sampling_rate_target_hz"] == 2000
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
