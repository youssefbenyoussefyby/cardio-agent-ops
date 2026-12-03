"""tools/merge_benchmark.py: deep-model folds join the DT/SVM report under one selection rule."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("merge_benchmark", ROOT / "tools" / "merge_benchmark.py")
merge_benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merge_benchmark)


def _fold(name, k, recall, spec_):
    return {"model": name, "fold": k, "contract": "mel_64x126_2k_v2", "recall_pathological": recall,
            "specificity": spec_, "precision_pathological": 0.5, "f1_pathological": 0.6,
            "balanced_accuracy": (recall + spec_) / 2, "roc_auc": 0.9, "threshold": 0.4,
            "per_source_recall": {"a": {"n_pathological": 10, "recall": recall}}, "history": [{"epoch": 1}]}


def _write(runs, name, recalls, spec_):
    runs.mkdir(exist_ok=True)
    for k, r in enumerate(recalls, 1):
        (runs / f"{name}_fold{k}.json").write_text(json.dumps(_fold(name, k, r, spec_)), encoding="utf-8")


def test_merge_keeps_controls_and_applies_the_selection_rule(tmp_path):
    report = json.loads((ROOT / "models" / "benchmark_report.json").read_text(encoding="utf-8"))
    report = {**report, "results": [r for r in report["results"] if r["name"] in ("svm_rbf", "decision_tree")
                                    or r["role"] != "candidate"]}
    svm = next(r for r in report["results"] if r["name"] == "svm_rbf" and r["role"] == "candidate")
    runs = tmp_path / "runs"
    _write(runs, "custom_cnn", [0.70, 0.72, 0.74], 0.8)                      # clearly lower recall
    _write(runs, "resnet18", [svm["recall_pathological_mean"] + 0.03] * 3, 0.6)  # higher recall wins

    merged = merge_benchmark.merge(report, runs)
    assert merged["winner"] == "resnet18" and merged["deployed_model"] == "svm_rbf"
    cnn = next(r for r in merged["results"] if r["name"] == "custom_cnn")
    assert cnn["recall_pathological_mean"] == pytest.approx(0.72)
    assert cnn["per_source_recall"]["a"] == {"n_pathological": 30, "recall": pytest.approx(0.72)}
    assert "history" not in cnn["folds"][0]
    assert sum(r["role"] != "candidate" for r in merged["results"]) == 2  # v1 controls untouched
    assert "custom_cnn" in merged["tables_markdown"]["benchmark_5"]

    # Merging again is idempotent.
    again = merge_benchmark.merge(merged, runs)
    assert [r["name"] for r in again["results"]] == [r["name"] for r in merged["results"]]


def test_model_still_training_is_pending_not_merged(tmp_path):
    report = json.loads((ROOT / "models" / "benchmark_report.json").read_text(encoding="utf-8"))
    # Start from a report where the model has not been merged yet (the committed one may already have it).
    report = {**report, "results": [r for r in report["results"] if r["name"] != "transformer_cnn"]}
    runs = tmp_path / "runs"
    _write(runs, "transformer_cnn", [0.7, 0.7], 0.8)
    merged = merge_benchmark.merge(report, runs)
    assert merged["pending"] == ["transformer_cnn"]
    assert "transformer_cnn" not in merged["candidates"]


def test_wrong_fold_set_is_refused(tmp_path):
    runs = tmp_path / "runs"
    _write(runs, "custom_cnn", [0.7, 0.7, 0.7], 0.8)
    (runs / "custom_cnn_fold3.json").rename(runs / "custom_cnn_fold2b.json")
    (runs / "custom_cnn_fold2b.json").write_text(json.dumps(_fold("custom_cnn", 2, 0.7, 0.8)), encoding="utf-8")
    with pytest.raises(ValueError, match="folds 1-3"):
        merge_benchmark.merge({"results": []}, runs)


def test_classical_runs_join_the_same_selection(tmp_path):
    report = json.loads((ROOT / "models" / "benchmark_report.json").read_text(encoding="utf-8"))
    classical = tmp_path / "classical"
    _write(classical, "random_forest", [0.75, 0.76, 0.77], 0.85)
    merged = merge_benchmark.merge(report, tmp_path / "none", classical)
    rf = next(r for r in merged["results"] if r["name"] == "random_forest")
    assert rf["recall_pathological_mean"] == pytest.approx(0.76) and "random_forest" in merged["candidates"]
