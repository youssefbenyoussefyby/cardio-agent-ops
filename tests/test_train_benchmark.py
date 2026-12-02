"""End-to-end test of the benchmark trainer on a tiny synthetic PCG dataset.

Exercises the real code path used to produce models/cardio_model_26.*:
folds.csv -> WAV features (cached) -> per-fold grouped search + OOF threshold
-> test-fold metrics -> recall-based selection -> ONNX export -> engine load.
"""

from __future__ import annotations

import csv
import io
import json
import sys

import numpy as np
import pytest
import soundfile as sf
from src import train_benchmark
from src.inference import AudioEngine
from src.preprocessor import FEATURE_CONTRACT_VERSION

N_RECORDINGS = 60  # 20 abnormal; each official-style train fold keeps >= 5 per class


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
    rng = np.random.default_rng(7)
    rows = []
    per_class_seen = {"normal": 0, "abnormal": 0}
    for i in range(N_RECORDINGS):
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


def test_trainer_benchmarks_selects_exports_and_serves(tiny_dataset, tmp_path, monkeypatch, capsys):
    export_dir = tmp_path / "models"
    report_path = tmp_path / "report.json"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    monkeypatch.setattr(sys, "argv", [
        "train_benchmark", "--dataset", str(tiny_dataset),
        "--export-dir", str(export_dir), "--report", str(report_path),
    ])

    assert train_benchmark.main() == 0

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["contract"] == FEATURE_CONTRACT_VERSION
    assert report["winner"] in train_benchmark.MODEL_NAMES
    for name in train_benchmark.MODEL_NAMES:
        folds = report["folds"][name]
        assert [f["fold"] for f in folds] == [1, 2, 3]
        for fold in folds:
            assert fold["n_train"] + fold["n_test"] == N_RECORDINGS
            assert 0.0 <= fold["recall_pathological"] <= 1.0
            assert 0.0 <= fold["threshold"] <= 1.0  # pure tree leaves give exact 0/1
    # The synthetic murmur is easy: the trainer must actually learn it.
    winner_summary = report["summary"][report["winner"]]
    assert winner_summary["roc_auc_mean"] > 0.9

    # Default slot holds the winner; both variants are exported and servable.
    default_meta = json.loads((export_dir / "cardio_model_26.json").read_text(encoding="utf-8"))
    assert default_meta["algorithm"] == report["winner"]
    assert default_meta["lifecycle"] == "selected"
    for name in train_benchmark.MODEL_NAMES:
        variant = export_dir / "variants" / name
        engine = AudioEngine(variant / "cardio_model_26.onnx", variant / "cardio_model_26.json",
                             load_variants=False)
        assert engine.loaded
    wav = (tiny_dataset / "wav" / "abnormal" / "a0000.wav").read_bytes()
    result = AudioEngine(export_dir / "cardio_model_26.onnx", export_dir / "cardio_model_26.json",
                         load_variants=False).analyze_wav(wav)
    assert result["predicted_class"] == "pathological"

    # Features are cached and reused on the next run.
    cache = tiny_dataset / f"features_{FEATURE_CONTRACT_VERSION}.npz"
    assert cache.is_file()
    recordings = train_benchmark.recordings_table(train_benchmark.load_folds(tiny_dataset))
    capsys.readouterr()
    train_benchmark.build_features(tiny_dataset, recordings, "v2")
    assert "loaded" in capsys.readouterr().out


def test_training_fold_without_enough_pathological_cases_fails_clearly():
    X = np.zeros((40, 26), dtype=np.float32)
    y = np.array([0] * 37 + [1] * 3)
    with pytest.raises(ValueError, match="3 pathological"):
        train_benchmark.fit_with_oof_threshold("svm_rbf", X, y, np.arange(40))


def test_v1_control_cannot_be_exported(tiny_dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    monkeypatch.setattr(train_benchmark, "run_folds", lambda *a, **k: {
        "folds": {}, "summary": {n: {"recall_mean": 0.8, "specificity_mean": 0.8,
                                     **{f"{m}_{s}": 0.5 for m in ("recall_pathological", "specificity",
                                        "precision_pathological", "f1_pathological", "roc_auc", "threshold")
                                        for s in ("mean", "std")}}
                                 for n in train_benchmark.MODEL_NAMES}})
    monkeypatch.setattr(train_benchmark, "build_features", lambda *a, **k: np.zeros((N_RECORDINGS, 26)))
    monkeypatch.setattr(sys, "argv", [
        "train_benchmark", "--dataset", str(tiny_dataset), "--contract", "v1",
        "--export-dir", str(tmp_path / "models"),
    ])
    with pytest.raises(SystemExit, match="v2"):
        train_benchmark.main()
