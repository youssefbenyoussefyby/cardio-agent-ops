import csv
import io
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

# Ensure services directories and root are in sys.path
root_dir = Path(__file__).resolve().parent.parent
gateway_dir = root_dir / "services" / "api-gateway"
audio_engine_dir = root_dir / "services" / "audio-engine"

# The gateway reads UPLOAD_DIR at import time and defaults to the container
# path /data/uploads, which is not writable on a test runner (and resolves to
# C:\data\uploads on Windows). Point it at a writable temp directory before
# importing the app. setdefault so a real UPLOAD_DIR still wins in Docker.
TEST_UPLOAD_DIR = Path(tempfile.gettempdir()) / "cardio-agent-ops-test-uploads"
os.environ.setdefault("UPLOAD_DIR", str(TEST_UPLOAD_DIR))
# The audio engine warms its JIT kernels at import; tests do not need it.
os.environ.setdefault("AUDIO_ENGINE_WARMUP", "0")

if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))
if str(gateway_dir) not in sys.path:
    sys.path.insert(0, str(gateway_dir))
if str(audio_engine_dir) not in sys.path:
    sys.path.insert(0, str(audio_engine_dir))

from app.main import app  # noqa: E402


@pytest.fixture
def client():
    """FastAPI TestClient fixture."""
    return TestClient(app)


@pytest.fixture
def valid_wav_bytes():
    """Returns minimal 44-byte valid RIFF/WAVE PCM audio file header."""
    header = bytearray(44)
    header[0:4] = b"RIFF"
    # File size - 8 = 36
    header[4:8] = (36).to_bytes(4, byteorder="little")
    header[8:12] = b"WAVE"
    header[12:16] = b"fmt "
    header[16:20] = (16).to_bytes(4, byteorder="little")  # Subchunk1Size (16 for PCM)
    header[20:22] = (1).to_bytes(2, byteorder="little")   # AudioFormat (1 for PCM)
    header[22:24] = (1).to_bytes(2, byteorder="little")   # NumChannels (1 mono)
    header[24:28] = (2000).to_bytes(4, byteorder="little") # SampleRate (2000Hz target)
    header[28:32] = (4000).to_bytes(4, byteorder="little") # ByteRate (2000 * 1 * 2)
    header[32:34] = (2).to_bytes(2, byteorder="little")   # BlockAlign
    header[34:36] = (16).to_bytes(2, byteorder="little")  # BitsPerSample
    header[36:40] = b"data"
    header[40:44] = (0).to_bytes(4, byteorder="little")   # Subchunk2Size
    return bytes(header)


def _pcg(abnormal: bool, rng: np.random.Generator, sr: int = 2_000, seconds: float = 3.0) -> np.ndarray:
    """S1/S2-like bursts; abnormal recordings get a systolic noise murmur."""
    t = np.arange(int(sr * seconds)) / sr
    x = np.zeros_like(t)
    for beat in np.arange(0.2, seconds - 0.4, 0.8):
        x += np.exp(-((t - beat) ** 2) / (2 * 0.02**2)) * np.sin(2 * np.pi * 60 * t)
        x += 0.6 * np.exp(-((t - beat - 0.3) ** 2) / (2 * 0.015**2)) * np.sin(2 * np.pi * 90 * t)
        if abnormal:
            window = (t > beat + 0.05) & (t < beat + 0.28)
            x[window] += rng.normal(0, 0.35, window.sum()) * np.sin(2 * np.pi * 180 * t[window])
    x += rng.normal(0, 0.01, len(t))
    return (x / np.max(np.abs(x)) * 0.5).astype(np.float32)


@pytest.fixture()
def tiny_dataset(tmp_path):
    import soundfile as sf  # local: the minimal ml-contract CI job has no soundfile

    rng = np.random.default_rng(7)
    rows = []
    per_class_seen = {"normal": 0, "abnormal": 0}
    for i in range(60):  # 20 abnormal; each train fold keeps >= 5 per class
        abnormal = i % 3 == 0
        cls = "abnormal" if abnormal else "normal"
        name = f"a{i:04d}"
        # Stratified: deal each class round-robin over the three test folds.
        test_fold = 1 + per_class_seen[cls] % 3
        per_class_seen[cls] += 1
        folder = tmp_path / "wav" / cls
        folder.mkdir(parents=True, exist_ok=True)
        buffer = io.BytesIO()
        sf.write(buffer, _pcg(abnormal, rng), 2_000, format="WAV", subtype="PCM_16")
        (folder / f"{name}.wav").write_bytes(buffer.getvalue())
        for k in (1, 2, 3):
            rows.append({"name": name, "class": cls, "label": int(abnormal), "source": "a",
                         "patient_group": name, "fold": k,
                         "split": "test" if k == test_fold else "train"})
    with (tmp_path / "folds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return tmp_path
