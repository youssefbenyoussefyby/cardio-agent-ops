"""Mel-window contract, the three deep architectures, their trainer and serving.

The architecture/trainer tests need PyTorch (requirements-train.txt) and are
skipped without it; the window contract and serving checks only need librosa
and ONNX Runtime.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from src.preprocessor import (
    MEL_CONTRACT_VERSION,
    MEL_WINDOW_FRAMES,
    MEL_WINDOW_SHAPE,
    MEL_WINDOW_STEP,
    TARGET_SR,
    condition_signal,
    log_mel_spectrogram,
    mel_windows,
)


def _tone_bursts(seconds: float, gain: float = 0.5) -> np.ndarray:
    t = np.arange(int(TARGET_SR * seconds)) / TARGET_SR
    beats = (np.sin(2 * np.pi * 1.2 * t) > 0.95).astype(np.float32)
    return (gain * beats * np.sin(2 * np.pi * 80 * t)).astype(np.float32)


def test_short_recording_gives_one_padded_window():
    windows = mel_windows(_tone_bursts(0.7))
    assert windows.shape == (1, *MEL_WINDOW_SHAPE)
    assert windows.dtype == np.float32 and np.isfinite(windows).all()


def test_window_count_follows_the_contract():
    seconds = 10.0
    frames = log_mel_spectrogram(_tone_bursts(seconds)).shape[1]
    assert frames == 1 + int(TARGET_SR * seconds) // 32
    expected = 1 + (frames - MEL_WINDOW_FRAMES) // MEL_WINDOW_STEP
    windows = mel_windows(_tone_bursts(seconds))
    assert windows.shape == (expected, *MEL_WINDOW_SHAPE)
    # Each window is standardised on its own.
    assert np.allclose(windows.mean(axis=(1, 2, 3)), 0.0, atol=1e-4)
    assert np.allclose(windows.std(axis=(1, 2, 3)), 1.0, atol=1e-3)


def test_windows_are_gain_invariant_after_conditioning():
    # Gain invariance comes from the contract's peak normalisation (condition_signal).
    quiet = mel_windows(condition_signal(_tone_bursts(4.0, 0.05), TARGET_SR))
    loud = mel_windows(condition_signal(_tone_bursts(4.0, 0.9), TARGET_SR))
    assert np.allclose(quiet, loud, atol=5e-3)  # float32 noise in bins at the -100 dB floor


# ---------------------------------------------------------------------------
# PyTorch parts
# ---------------------------------------------------------------------------
torch = pytest.importorskip("torch")
from src import dl_models, train_deep  # noqa: E402
from src.inference import AudioEngine  # noqa: E402


@pytest.mark.parametrize("name", dl_models.MODEL_NAMES)
def test_architecture_forward_and_onnx_parity(name, tmp_path):
    model = dl_models.build_model(name, pretrained=False).eval()
    x = torch.randn(3, *MEL_WINDOW_SHAPE)
    with torch.no_grad():
        assert model(x).shape == (3, 2)
    info = dl_models.export_onnx(model, tmp_path / "m.onnx", np.random.default_rng(0)
                                 .standard_normal((5, *MEL_WINDOW_SHAPE)).astype(np.float32))
    assert info["max_logit_error"] < 1e-3
    assert info["input_shape"] == [None, *MEL_WINDOW_SHAPE]


def test_resnet18_stem_is_single_channel():
    model = dl_models.build_model("resnet18", pretrained=False)
    assert model.conv1.in_channels == 1 and model.fc.out_features == 2


def test_deep_trainer_benchmarks_exports_and_serves(tiny_dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    runs, export = tmp_path / "runs", tmp_path / "models"
    argv = ["--dataset", str(tiny_dataset), "--models", "custom_cnn", "--runs-dir", str(runs),
            "--export-dir", str(export), "--epochs", "3", "--patience", "2", "--batch-size", "16",
            "--no-pretrained"]
    assert train_deep.main(argv) == 0

    for k in (1, 2, 3):
        row = json.loads((runs / f"custom_cnn_fold{k}.json").read_text(encoding="utf-8"))
        assert row["n_train"] + row["n_test"] == 60
        assert row["n_fit"] + row["n_val"] == row["n_train"]
        assert 1 <= row["best_epoch"] <= 3 and len(row["history"]) <= 3
        assert 0.0 <= row["threshold"] <= 1.0
        assert {"train_loss", "val_loss", "val_roc_auc"} <= set(row["history"][0])

    variant = export / "variants" / "custom_cnn"
    meta = json.loads((variant / "cardio_model.json").read_text(encoding="utf-8"))
    assert meta["input_type"] == "mel_windows"
    assert meta["feature_contract_version"] == MEL_CONTRACT_VERSION
    assert meta["training"]["test_folds_used_for_tuning"] is False
    assert meta["pathological_recall"] is not None

    engine = AudioEngine(variant / "cardio_model.onnx", variant / "cardio_model.json", load_variants=False)
    assert engine.loaded
    result = engine.analyze_wav((tiny_dataset / "wav" / "abnormal" / "a0000.wav").read_bytes())
    assert result["algorithm"] == "custom_cnn"
    assert 0.0 <= result["pathological_probability"] <= 1.0

    # Resumable: a second run skips every finished (model, fold) and reuses the window cache.
    before = {p.name: p.stat().st_mtime_ns for p in runs.iterdir()}
    resume = ["--dataset", str(tiny_dataset), "--models", "custom_cnn", "--runs-dir", str(runs),
              "--no-pretrained"]
    assert train_deep.main(resume) == 0
    assert {p.name: p.stat().st_mtime_ns for p in runs.iterdir()} == before


def test_engine_refuses_window_model_with_wrong_contract(tiny_dataset, tmp_path):
    model = dl_models.build_model("custom_cnn", pretrained=False)
    probe = np.zeros((2, *MEL_WINDOW_SHAPE), dtype=np.float32)
    trained = {"model": model, "threshold": 0.5, "best_epoch": 1, "val_roc_auc": 0.5}
    meta = train_deep.export_deep(trained, "custom_cnn", None, probe, 1, tmp_path, "test")
    meta["feature_contract_version"] = "mel_64x64_44k_v1"
    (tmp_path / "cardio_model.json").write_text(json.dumps(meta), encoding="utf-8")
    from src.preprocessor import FeatureContractError

    with pytest.raises(FeatureContractError):
        AudioEngine(tmp_path / "cardio_model.onnx", tmp_path / "cardio_model.json", load_variants=False)


def test_engine_loads_window_variants_beside_the_svm(tmp_path, monkeypatch):
    """A variants/<name>/cardio_model.* folder is picked up next to cardio_model_26.* ones."""
    from src import inference

    model = dl_models.build_model("transformer_cnn", pretrained=False)
    trained = {"model": model, "threshold": 0.4, "best_epoch": 1, "val_roc_auc": 0.5}
    train_deep.export_deep(trained, "transformer_cnn", None, np.zeros((2, *MEL_WINDOW_SHAPE), np.float32),
                           1, tmp_path / "variants" / "transformer_cnn", "test")
    monkeypatch.setattr(inference, "MODEL_VARIANTS_DIR", tmp_path / "variants")
    engine = AudioEngine(tmp_path / "missing.onnx", tmp_path / "missing.json")
    assert "transformer_cnn" in engine.models
    assert engine.models["transformer_cnn"]["meta"]["input_type"] == "mel_windows"
