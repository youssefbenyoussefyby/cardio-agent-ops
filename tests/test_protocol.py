"""The training protocol must never let test-fold recordings reach model fitting.

The audit found models trained on the union of train_kfold1..3 and then scored
on test_kfold1..3, which share ~96% of their files. These tests pin the fixed
protocol: per fold, search/threshold/fit see only train_kfoldK rows, and the
test fold is only ever scored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from src import train_benchmark
from src.selection import binary_metrics, pick_threshold, select_winner


def _toy_folds() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """30 recordings in 3 test folds; train_kfoldK = the other two test folds."""
    names = [f"r{i:02d}" for i in range(30)]
    labels = [i % 3 == 0 for i in range(30)]  # ~1/3 pathological
    test_fold = {name: 1 + (i % 3) for i, name in enumerate(names)}
    rows = []
    for name, label in zip(names, labels):
        cls = "abnormal" if label else "normal"
        for k in (1, 2, 3):
            split = "test" if test_fold[name] == k else "train"
            rows.append({"name": name, "class": cls, "label": int(label), "source": "a",
                         "patient_group": name, "fold": k, "split": split})
    folds = pd.DataFrame(rows)
    folds["key"] = folds["class"] + "/" + folds["name"]
    recordings = train_benchmark.recordings_table(folds)
    # Feature 0 encodes the row index so the spy can tell which recordings it saw.
    X = np.zeros((len(recordings), 26), dtype=np.float32)
    X[:, 0] = np.arange(len(recordings))
    return folds, recordings, X


class _ScoreOnly:
    def predict_proba(self, X):
        p = np.full(len(X), 0.5)
        return np.column_stack([1 - p, p])


def test_test_fold_rows_never_reach_fitting(monkeypatch):
    folds, recordings, X = _toy_folds()
    seen: list[set[int]] = []

    def spy(name, X_train, y_train, groups):
        seen.append({int(v) for v in X_train[:, 0]})
        return _ScoreOnly(), {}, 0.5, 0.5

    monkeypatch.setattr(train_benchmark, "fit_with_oof_threshold", spy)
    train_benchmark.run_folds(folds, recordings, X, "v2", mlflow=None)

    index = {key: i for i, key in enumerate(recordings["key"])}
    calls = iter(seen)
    for k in (1, 2, 3):
        test_rows = {index[key] for key in folds[(folds.fold == k) & (folds.split == "test")]["key"]}
        train_rows = {index[key] for key in folds[(folds.fold == k) & (folds.split == "train")]["key"]}
        for _ in train_benchmark.MODEL_NAMES:
            fitted = next(calls)
            assert fitted == train_rows
            assert not (fitted & test_rows), f"fold {k}: test rows reached fitting"


def test_overlapping_fold_definition_is_refused(monkeypatch):
    folds, recordings, X = _toy_folds()
    leaked = folds[(folds.fold == 1) & (folds.split == "test")].iloc[[0]].assign(split="train")
    folds = pd.concat([folds, leaked], ignore_index=True)
    monkeypatch.setattr(train_benchmark, "fit_with_oof_threshold",
                        lambda *a, **k: (_ScoreOnly(), {}, 0.5, 0.5))
    with pytest.raises(ValueError, match="both train and test"):
        train_benchmark.run_folds(folds, recordings, X, "v2", mlflow=None)


def test_pick_threshold_reaches_recall_target_with_best_specificity():
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.65, 0.5, 0.3, 0.1, 0.05])
    thr = pick_threshold(y, p, min_recall=0.8)
    assert thr == pytest.approx(0.6)  # 4/5 positives >= 0.6; any higher drops recall
    m = binary_metrics(y, p, thr)
    assert m["recall_pathological"] == pytest.approx(0.8)
    assert m["specificity"] == pytest.approx(0.8)  # only 0.65 is a false positive


def test_select_winner_prefers_recall_then_specificity():
    summaries = {
        "a": {"recall_mean": 0.80, "specificity_mean": 0.60},
        "b": {"recall_mean": 0.79, "specificity_mean": 0.75},  # within 0.02: tie -> specificity
        "c": {"recall_mean": 0.70, "specificity_mean": 0.95},  # clearly lower recall
    }
    assert select_winner(summaries) == "b"


def test_pick_threshold_keeps_exact_zero_and_one_probabilities():
    """Decision trees emit exact 0/1 probabilities; the operating point must not be replaced."""
    y = np.array([1] * 10 + [0] * 10)
    p_confident = np.array([1.0] * 9 + [0.2] + [0.0] * 10)
    assert pick_threshold(y, p_confident, min_recall=0.8) == 1.0
    assert binary_metrics(y, p_confident, 1.0)["recall_pathological"] == pytest.approx(0.9)
    p_weak = np.array([0.0] * 10 + [0.0] * 10)
    assert pick_threshold(y, p_weak, min_recall=0.8) == 0.0  # only "flag everything" reaches 0.8
    assert pick_threshold(np.zeros(4), np.full(4, 0.3)) == 0.5  # no positives: nothing to tune
