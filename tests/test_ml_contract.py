"""Deployed-model contract tests.

These run in CI on every push and guard against train/serve drift:
  * cardio/models/cardio_model.onnx loads under ONNX Runtime
  * input is a single 29-feature vector named "mfcc_vector"
  * output is "[N, 2] probabilities" named "probabilities"
  * cardio_model.json declares threshold + n_features=29 + output_type probs
  * meta onnx_sha256 matches the served ONNX file (provenance)

Run locally:
    cd cardio
    ../venv/Scripts/python.exe -m pytest tests/test_ml_contract.py -q
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
ONNX_PATH = MODELS / "cardio_model.onnx"
META_PATH = MODELS / "cardio_model.json"
N_FEATURES = 29


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.fixture
def session():
    assert ONNX_PATH.exists(), f"missing {ONNX_PATH}"
    return ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])


@pytest.fixture
def meta():
    assert META_PATH.exists(), f"missing {META_PATH}"
    return json.loads(META_PATH.read_text(encoding="utf-8"))


def test_onnx_loads(session):
    assert session is not None


def test_input_is_29_feature_vector(session, meta):
    inputs = session.get_inputs()
    assert len(inputs) == 1, f"expected a single input, got {[i.name for i in inputs]}"
    inp = inputs[0]
    assert inp.name == "mfcc_vector", inp.name
    assert inp.shape == [None, N_FEATURES], inp.shape
    assert meta.get("n_features") == N_FEATURES
    assert len(meta.get("feature_names", [])) == N_FEATURES


def test_output_is_probabilities(session, meta):
    outputs = session.get_outputs()
    names = [o.name for o in outputs]
    assert "probabilities" in names, f"expected a 'probabilities' output, got {names}"
    out = next(o for o in outputs if o.name == "probabilities")
    assert out.shape == [None, 2], out.shape
    assert meta.get("output_type") == "probs"


def test_meta_has_threshold_and_sha(meta):
    assert "threshold" in meta and isinstance(meta["threshold"], (int, float))
    assert 0.0 < float(meta["threshold"]) < 1.0
    assert meta.get("class_names") == ["normal", "pathological"]


def test_onnx_sha256_matches_meta(session, meta):
    """Provenance gate: the served ONNX must equal the hash in its metadata."""
    declared = str(meta.get("onnx_sha256") or "").strip().lower()
    assert declared, "cardio_model.json must declare onnx_sha256"
    served = _sha256(ONNX_PATH)
    assert served == declared, f"onnx sha256 drift: served={served} declared={declared}"


def test_onnx_runs_dummy_batch(session):
    dummy = np.zeros((1, N_FEATURES), dtype=np.float32)
    inp_name = session.get_inputs()[0].name
    probs = session.run(["probabilities"], {inp_name: dummy})[0]
    assert probs.shape == (1, 2), probs.shape
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5), "probabilities must sum to 1"


def test_engine_stamps_provenance_on_each_prediction(meta):
    """Every prediction must identify the exact model file and operating point."""
    import io
    import sys
    import wave

    sys.path.insert(0, str(ROOT / "services" / "audio-engine"))
    from src.inference import AudioEngine

    engine = AudioEngine(model_path=ONNX_PATH, meta_path=META_PATH)
    assert engine.loaded, "deployed ONNX did not load"

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(2000)
        wav.writeframes(b"\x00\x01" * 4000)

    result = engine.analyze_wav(buf.getvalue())
    assert result["model_sha256"] == _sha256(ONNX_PATH), result["model_sha256"]
    assert result["threshold"] == pytest.approx(float(meta["threshold"]))
    assert result["predicted_class"] in {"normal", "pathological"}
    assert 0.0 <= result["pathological_probability"] <= 1.0
