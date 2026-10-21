import os
import sys
import tempfile
from pathlib import Path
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
