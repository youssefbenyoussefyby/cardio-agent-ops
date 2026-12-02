from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "audio-engine"))

from src.inference import AudioEngine  # noqa: E402
from src.preprocessor import FEATURE_CONTRACT_VERSION, N_FEATURES, FeatureContractError  # noqa: E402
from src.train_canonical import TRAIN_FOLDERS, TrainingDataError, export_candidate, load_training_fold, make_pipeline  # noqa: E402


def _small_fit_data():
    rng = np.random.default_rng(24)
    X = rng.normal(0.0, 0.3, size=(48, N_FEATURES)).astype(np.float32)
    y = np.asarray([0] * 24 + [1] * 24, dtype=np.int64)
    X[y == 1, :4] += 1.25
    return X, y


def _write_test_wav(path: Path) -> bytes:
    sample_rate = 44_100
    t = np.arange(sample_rate, dtype=np.float32) / sample_rate
    samples = (0.15 * np.sin(2 * np.pi * 90 * t)).astype(np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, samples, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def _export_fixture(tmp_path: Path):
    X, y = _small_fit_data()
    pipeline = make_pipeline()
    pipeline.fit(X, y)
    manifest = [
        {"fold": "train_kfold1", "class": "normal", "base_name": "fixture-normal", "label": 0, "data_sha256": "fixture"},
        {"fold": "train_kfold1", "class": "abnormal", "base_name": "fixture-abnormal", "label": 1, "data_sha256": "fixture"},
    ]
    meta = export_candidate(
        pipeline,
        X,
        tmp_path,
        train_folder="train_kfold1",
        dataset_root=tmp_path / "fixture-dataset",
        training_manifest=manifest,
        y=y,
    )
    return X, y, pipeline, tmp_path / "cardio_model_26_candidate.onnx", tmp_path / "cardio_model_26_candidate.json", meta


def test_training_loader_reads_only_exact_train_sidecars(tmp_path):
    for class_name, label in (("normal", 0), ("abnormal", 1)):
        folder = tmp_path / "train_kfold2" / class_name
        folder.mkdir(parents=True)
        (folder / f"record-{label}.wav").write_bytes(b"fixture placeholder")
        matrix = np.full((13, 5), label + 0.25, dtype=np.float32)
        with (folder / f"record-{label}.data").open("wb") as handle:
            np.save(handle, matrix)
    (tmp_path / "train_kfold2" / "normal" / "wav-without-sidecar.wav").write_bytes(b"fixture")
    with (tmp_path / "train_kfold2" / "abnormal" / "sidecar-without-wav.data").open("wb") as handle:
        np.save(handle, np.ones((13, 5), dtype=np.float32))

    X, y, manifest, incomplete = load_training_fold(tmp_path, "train_kfold2")
    assert X.shape == (2, N_FEATURES)
    assert y.tolist() == [1, 0] or y.tolist() == [0, 1]
    assert len(manifest) == 2
    assert incomplete == {
        "normal": {"missing_wav": 0, "missing_data": 1},
        "abnormal": {"missing_wav": 1, "missing_data": 0},
    }
    assert {row["class"] for row in manifest} == {"normal", "abnormal"}
    assert TRAIN_FOLDERS == {"train_kfold1", "train_kfold2", "train_kfold3"}


def test_training_loader_rejects_test_folders(tmp_path):
    with pytest.raises(TrainingDataError, match="test data are never opened"):
        load_training_fold(tmp_path, "test_kfold1")


def test_exported_onnx_is_26_features_with_scaler_and_svm(tmp_path):
    _, _, _, model_path, metadata_path, metadata = _export_fixture(tmp_path)
    model = onnx.load(str(model_path))
    onnx.checker.check_model(model)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    assert [(item.name, item.shape) for item in session.get_inputs()] == [
        ("mfcc_vector", [None, 26])
    ]
    assert "probabilities" in {item.name for item in session.get_outputs()}
    assert [node.op_type for node in model.graph.node] == ["Scaler", "SVMClassifier", "Cast"]
    assert metadata["n_features"] == 26
    assert len(metadata["feature_names"]) == 26
    assert metadata["feature_contract_version"] == FEATURE_CONTRACT_VERSION
    assert metadata["lifecycle"] == "candidate_unselected"
    assert metadata["training"]["test_folds_used"] is False
    assert json.loads(metadata_path.read_text(encoding="utf-8"))["onnx"]["label_agreement"] == 1.0


@pytest.mark.parametrize("width", [25, 27])
def test_inference_rejects_wrong_feature_dimension_without_padding(tmp_path, width):
    _, _, _, model_path, metadata_path, _ = _export_fixture(tmp_path)
    engine = AudioEngine(model_path=model_path, meta_path=metadata_path)
    with pytest.raises(FeatureContractError, match="Expected exactly 26"):
        engine._infer({"mfcc_vector": np.zeros(width, dtype=np.float32)})


def test_wav_to_canonical_features_to_onnx_prediction(tmp_path):
    _, _, _, model_path, metadata_path, _ = _export_fixture(tmp_path)
    engine = AudioEngine(model_path=model_path, meta_path=metadata_path)
    assert engine.loaded
    result = engine.analyze_wav(_write_test_wav(tmp_path / "fixture.wav"))
    assert result["predicted_class"] in {"normal", "pathological"}
    assert 0.0 <= result["pathological_probability"] <= 1.0
    assert result["sampling_rate_hz"] == 44_100
    assert result["window_seconds"] is None


def test_legacy_29_feature_model_is_rejected_by_canonical_engine():
    legacy_model = ROOT / "models" / "cardio_model.onnx"
    legacy_metadata = ROOT / "models" / "cardio_model.json"
    if not legacy_model.is_file() or not legacy_metadata.is_file():
        pytest.skip("Historical 29-feature artifact is not present")
    with pytest.raises(FeatureContractError, match="legacy models must not be served"):
        AudioEngine(model_path=legacy_model, meta_path=legacy_metadata)
