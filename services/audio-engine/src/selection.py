"""Operating-point and model-selection rules for the PCG classifier.

The project brief selects models on **pathological recall**. Recall alone is
maximised by calling everything abnormal, so the operating point is chosen as
"the best specificity that still reaches a recall target", and models are
ranked by recall with specificity as the tie-break.

Both rules only ever see training-side data: thresholds come from out-of-fold
probabilities inside a training fold, never from the test fold they are then
evaluated on.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

RECALL_TARGET = 0.80
RECALL_TIE_TOLERANCE = 0.02


def pick_threshold(
    y_true: Iterable[int], p_pathological: Iterable[float], min_recall: float = RECALL_TARGET
) -> float:
    """Highest threshold whose recall on these labels is >= ``min_recall``.

    The highest such threshold gives the best specificity at the recall target.
    Any value in [0, 1] is a valid operating point for ``p >= threshold``
    (trees often emit exactly 0.0 or 1.0), so it is returned unmodified. With no
    positive examples there is nothing to calibrate and 0.5 is returned.
    """
    y = np.asarray(list(y_true), dtype=int)
    p = np.asarray(list(p_pathological), dtype=float)
    if y.shape != p.shape or y.size == 0:
        raise ValueError("labels and probabilities must be non-empty and aligned")
    positives = p[y == 1]
    if positives.size == 0:
        return 0.5
    # Recall(t) = mean(positives >= t). The largest t with recall >= target is
    # the k-th largest positive score, k = ceil(target * n_positives).
    k = int(np.ceil(min_recall * positives.size))
    k = min(max(k, 1), positives.size)
    return float(np.sort(positives)[::-1][k - 1])


def binary_metrics(
    y_true: Iterable[int], p_pathological: Iterable[float], threshold: float
) -> dict[str, Any]:
    """Recall/specificity/precision/F1/accuracy/ROC-AUC + confusion counts."""
    from sklearn.metrics import roc_auc_score

    y = np.asarray(list(y_true), dtype=int)
    p = np.asarray(list(p_pathological), dtype=float)
    pred = (p >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else float("nan")
    return {
        "recall_pathological": recall,
        "specificity": specificity,
        "precision_pathological": precision,
        "f1_pathological": f1,
        "accuracy": (tp + tn) / len(y) if len(y) else 0.0,
        "balanced_accuracy": (recall + specificity) / 2,
        "roc_auc": auc,
        "threshold": float(threshold),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def select_winner(summaries: dict[str, dict[str, float]]) -> str:
    """Pick the model with the highest mean test recall; near-ties go to specificity.

    ``summaries`` maps model name -> {"recall_mean": ..., "specificity_mean": ...}.
    Every model within ``RECALL_TIE_TOLERANCE`` of the best recall is a
    candidate; the most specific candidate wins.
    """
    if not summaries:
        raise ValueError("no models to select from")
    best_recall = max(s["recall_mean"] for s in summaries.values())
    candidates = {
        name: s for name, s in summaries.items()
        if s["recall_mean"] >= best_recall - RECALL_TIE_TOLERANCE
    }
    return max(candidates, key=lambda name: (candidates[name]["specificity_mean"], candidates[name]["recall_mean"]))
