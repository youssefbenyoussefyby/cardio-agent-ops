"""Contract checks for the canonical model path and preserved legacy artifact."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "audio-engine"))

from src.inference import META_PATH, MODEL_PATH, AudioEngine  # noqa: E402
from src.preprocessor import FEATURE_CONTRACT_VERSION, N_FEATURES  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def test_default_production_path_is_versioned_26_feature_model():
    assert MODEL_PATH.name == "cardio_model_26.onnx"
    assert META_PATH.name == "cardio_model_26.json"
    assert MODEL_PATH != ROOT / "models" / "cardio_model.onnx"
    # This checkout intentionally has no promoted 26-feature artifact yet.
    # Absence must leave the service unready, never load the legacy model.
    if not MODEL_PATH.exists():
        assert not AudioEngine().loaded


def test_preserved_model_is_marked_legacy_and_still_hash_valid():
    legacy_model = ROOT / "models" / "cardio_model.onnx"
    legacy_meta = ROOT / "models" / "cardio_model.json"
    assert legacy_model.is_file()
    metadata = json.loads(legacy_meta.read_text(encoding="utf-8"))
    assert metadata.get("lifecycle") == "legacy_29"
    assert metadata.get("production_eligible") is False
    assert metadata.get("n_features") == 29
    assert _sha256(legacy_model) == metadata.get("onnx_sha256")
    session = ort.InferenceSession(str(legacy_model), providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape == [None, 29]


def test_canonical_preprocessor_contract_is_26():
    assert N_FEATURES == 26
    assert FEATURE_CONTRACT_VERSION == "mfcc_mean_std_26_v1"
