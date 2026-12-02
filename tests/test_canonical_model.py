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
from src.train_benchmark import export_model, make_estimator  # noqa: E402
from src.train_canonical import (  # noqa: E402
    SIDECAR_CONTRACT_VERSION,
    TRAIN_FOLDERS,
    TrainingDataError,
    export_candidate,
    load_training_fold,
    make_pipeline,
)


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


_FAKE_SUMMARY = {
    "recall_pathological_mean": 0.8, "recall_pathological_std": 0.02,
    "specificity_mean": 0.84, "specificity_std": 0.01,
    "precision_pathological_mean": 0.6, "precision_pathological_std": 0.01,
    "recall_mean": 0.8,
}


def _serving_fixture(tmp_path: Path, name: str = "svm_rbf", threshold: float = 0.4):
    """Export a model the way train_benchmark does for deployment."""
    X, y = _small_fit_data()
    model = make_estimator(name).fit(X, y)
    meta = export_model(model, name, threshold, _FAKE_SUMMARY, {"classifier__C": 1.0}, X, len(y),
                        tmp_path, "test_fixture")
    return X, y, model, tmp_path / "cardio_model_26.onnx", tmp_path / "cardio_model_26.json", meta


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
    # Sidecars are 44.1 kHz MFCCs: the artifact must say so, not claim the serving contract.
    assert metadata["feature_contract_version"] == SIDECAR_CONTRACT_VERSION != FEATURE_CONTRACT_VERSION
    assert metadata["preprocessing"]["sample_rate_hz"] == 44_100
    assert metadata["lifecycle"] == "candidate_unselected"
    assert metadata["training"]["test_folds_used"] is False
    assert json.loads(metadata_path.read_text(encoding="utf-8"))["onnx"]["label_agreement"] == 1.0


def test_engine_refuses_sidecar_trained_candidate(tmp_path):
    """A 44.1 kHz sidecar model must never be served with 2 kHz features."""
    _, _, _, model_path, metadata_path, _ = _export_fixture(tmp_path)
    with pytest.raises(FeatureContractError):
        AudioEngine(model_path=model_path, meta_path=metadata_path, load_variants=False)


@pytest.mark.parametrize("name", ["svm_rbf", "decision_tree"])
def test_benchmark_export_is_servable_with_parity_and_threshold(tmp_path, name):
    X, _, model, model_path, metadata_path, meta = _serving_fixture(tmp_path, name, threshold=0.4)
    assert meta["feature_contract_version"] == FEATURE_CONTRACT_VERSION
    assert meta["preprocessing"]["target_sample_rate_hz"] == 2_000
    assert meta["algorithm"] == name and meta["threshold"] == 0.4
    assert meta["onnx"]["max_probability_error"] < 1e-4
    engine = AudioEngine(model_path=model_path, meta_path=metadata_path, load_variants=False)
    assert engine.loaded
    # The served decision uses the exported threshold, not 0.5.
    p = model.predict_proba(X)[:, 1]
    for row, prob in zip(X[:12], p[:12]):
        predicted, served_p, _ = engine._infer({"mfcc_vector": row})
        assert served_p == pytest.approx(prob, abs=1e-4)
        if abs(prob - 0.4) > 1e-3:
            assert predicted == int(prob >= 0.4)


@pytest.mark.parametrize("width", [25, 27])
def test_inference_rejects_wrong_feature_dimension_without_padding(tmp_path, width):
    _, _, _, model_path, metadata_path, _ = _serving_fixture(tmp_path)
    engine = AudioEngine(model_path=model_path, meta_path=metadata_path)
    with pytest.raises(FeatureContractError, match="Expected exactly 26"):
        engine._infer({"mfcc_vector": np.zeros(width, dtype=np.float32)})


def test_wav_to_canonical_features_to_onnx_prediction(tmp_path):
    _, _, _, model_path, metadata_path, _ = _serving_fixture(tmp_path)
    engine = AudioEngine(model_path=model_path, meta_path=metadata_path)
    assert engine.loaded
    result = engine.analyze_wav(_write_test_wav(tmp_path / "fixture.wav"))
    assert result["predicted_class"] in {"normal", "pathological"}
    assert 0.0 <= result["pathological_probability"] <= 1.0
    assert result["sampling_rate_hz"] == 2_000
    assert result["window_seconds"] is None


def test_legacy_29_feature_model_is_rejected_by_canonical_engine():
    legacy_model = ROOT / "models" / "cardio_model.onnx"
    legacy_metadata = ROOT / "models" / "cardio_model.json"
    if not legacy_model.is_file() or not legacy_metadata.is_file():
        pytest.skip("Historical 29-feature artifact is not present")
    with pytest.raises(FeatureContractError, match="legacy models must not be served"):
        AudioEngine(model_path=legacy_model, meta_path=legacy_metadata)
