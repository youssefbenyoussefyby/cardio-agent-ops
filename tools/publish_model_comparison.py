"""Publish the committed audio benchmark and training curves to MLflow.

The benchmark JSON is the source of truth. This script creates one comparable
MLflow run per model in ``audio-benchmark`` and attaches the model metadata,
fold results, and training history where epoch-based training was used.

    python tools/publish_model_comparison.py --tracking-uri http://localhost:5000
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "models" / "benchmark_report.json"
DEEP_RUNS = ROOT / "models" / "deep_runs"
EXPERIMENT = "audio-benchmark"
SOURCE_TAG = "comparison.source_sha256"

DESCRIPTIONS = {
    "decision_tree": "Classical CART decision tree on 26 MFCC mean/std features (2 kHz).",
    "svm_rbf": "RBF support-vector classifier on 26 MFCC mean/std features (2 kHz); selected production candidate.",
    "custom_cnn": "Custom 2D CNN on 64 x 126 log-Mel spectrogram windows (2 kHz).",
    "resnet18": "ImageNet-pretrained ResNet18 fine-tuned on 64 x 126 log-Mel spectrogram windows (2 kHz).",
}


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _deep_folds() -> dict[tuple[str, int], dict[str, Any]]:
    found: dict[tuple[str, int], dict[str, Any]] = {}
    if not DEEP_RUNS.exists():
        return found
    for path in DEEP_RUNS.glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("model") and row.get("fold") is not None:
            found[(str(row["model"]), int(row["fold"]))] = row
    return found


def _plot_comparison(rows: list[dict[str, Any]], destination: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    metrics = [
        ("recall_pathological", "Pathological recall"),
        ("specificity", "Specificity"),
        ("precision_pathological", "Pathological precision"),
        ("f1_pathological", "Pathological F1"),
        ("roc_auc", "ROC AUC"),
    ]
    names = [row["name"] for row in rows]
    x = np.arange(len(names))
    width = 0.15
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for index, (key, label) in enumerate(metrics):
        means = [_number(row.get(f"{key}_mean")) or 0.0 for row in rows]
        stds = [_number(row.get(f"{key}_std")) or 0.0 for row in rows]
        ax.bar(x + (index - 2) * width, means, width, yerr=stds,
               capsize=2, label=label)
    ax.set_ylabel("Score (mean ± standard deviation)")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x, names, rotation=12)
    ax.set_title("Audio model comparison — official three-fold test results")
    ax.legend(ncols=3, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def _plot_training_history(model: str, folds: list[dict[str, Any]], destination: Path) -> bool:
    histories = [(int(row["fold"]), row.get("history") or []) for row in folds]
    histories = [(fold, history) for fold, history in histories if history]
    if not histories:
        return False

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    series = (("train_loss", "Training loss"), ("val_loss", "Validation loss"),
              ("val_roc_auc", "Validation ROC AUC"))
    for ax, (key, title) in zip(axes, series):
        for fold, history in histories:
            epochs = [int(point["epoch"]) for point in history if key in point]
            values = [_number(point.get(key)) for point in history if key in point]
            ax.plot(epochs, values, marker=".", label=f"fold {fold}")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Loss / score")
    axes[-1].legend()
    fig.suptitle(f"{model}: training history by patient-held-out fold")
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)
    return True


def publish(tracking_uri: str, force: bool = False) -> int:
    import mlflow
    from mlflow.tracking import MlflowClient

    report_bytes = REPORT.read_bytes()
    report = json.loads(report_bytes)
    source_sha = hashlib.sha256(report_bytes).hexdigest()
    deep = _deep_folds()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    assert experiment is not None
    existing = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.`{SOURCE_TAG}` = '{source_sha}'",
        max_results=100,
    )
    done = {
        run.data.tags.get("model.name")
        for run in existing
        if run.info.status == "FINISHED"
    }
    for run in existing:
        if run.info.status == "RUNNING":
            client.set_terminated(run.info.run_id, status="KILLED")
    # A previous interrupted invocation can leave duplicate runs for the same
    # report snapshot. Keep the newest finished run per model; MLflow deletion
    # is soft-delete and the source report remains in the repo.
    for name in done:
        duplicates = [
            run for run in existing
            if run.data.tags.get("model.name") == name and run.info.status == "FINISHED"
        ]
        duplicates.sort(key=lambda run: run.info.start_time or 0, reverse=True)
        for duplicate in duplicates[1:]:
            client.delete_run(duplicate.info.run_id)
    published = 0

    with __import__("tempfile").TemporaryDirectory(prefix="cardio-model-compare-") as temp:
        temp_path = Path(temp)
        comparison_plot = temp_path / "model_comparison.png"
        _plot_comparison(report["results"], comparison_plot)
        comparison_json = temp_path / "benchmark_report.json"
        comparison_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        for row in report["results"]:
            name = str(row["name"])
            if name in done and not force:
                print(f"skipped {name}: this report is already in MLflow")
                continue
            folds = list(row.get("folds") or [])
            for fold_row in folds:
                if (name, int(fold_row.get("fold", 0))) in deep:
                    fold_row.update(deep[(name, int(fold_row["fold"]))])
            run_name = f"comparison-{name}-{source_sha[:8]}"
            with mlflow.start_run(run_name=run_name) as run:
                mlflow.set_tags({
                    SOURCE_TAG: source_sha,
                    "model.name": name,
                    "model.description": DESCRIPTIONS.get(name, "Audio classifier benchmark candidate."),
                    "model.input_contract": str(row.get("contract", "unknown")),
                    "model.role": str(row.get("role", "candidate")),
                    "training.protocol": str(report.get("protocol", "")),
                    "training.data_source": str(report.get("dataset", {}).get("sources", "")),
                    "training.test_folds_used_for_tuning": "false",
                    "comparison.winner": str(report.get("winner", "")),
                    "comparison.selection_rule": str(report.get("selection_rule", "")),
                })
                mlflow.log_params({
                    "algorithm": name,
                    "input_contract": str(row.get("contract", "unknown")),
                    "dataset_recordings": int(report.get("dataset", {}).get("recordings", 0)),
                    "dataset_normal": int(report.get("dataset", {}).get("normal", 0)),
                    "dataset_abnormal": int(report.get("dataset", {}).get("abnormal", 0)),
                    "fold_count": len(folds),
                    "selection_metric": str(report.get("selection_metric", "")),
                    **{f"hyperparameter.{key}": str(value)
                       for fold_row in folds[:1]
                       for key, value in (fold_row.get("params") or {}).items()},
                })
                metrics = {}
                for key, value in row.items():
                    number = _number(value)
                    if number is not None and (key.endswith("_mean") or key.endswith("_std")):
                        metrics[key] = number
                for fold_row in folds:
                    fold_index = int(fold_row.get("fold", 0))
                    for key in ("recall_pathological", "specificity", "precision_pathological",
                                "f1_pathological", "balanced_accuracy", "roc_auc", "threshold",
                                "val_roc_auc", "seconds", "best_epoch"):
                        number = _number(fold_row.get(key))
                        if number is not None:
                            metrics[f"fold_{fold_index}_{key}"] = number
                    for point in fold_row.get("history") or []:
                        epoch = int(point.get("epoch", 0))
                        for key in ("train_loss", "val_loss", "val_roc_auc"):
                            number = _number(point.get(key))
                            if number is not None:
                                mlflow.log_metric(f"fold_{fold_index}_{key}", number, step=epoch)
                if metrics:
                    mlflow.log_metrics(metrics)

                model_json = temp_path / f"{name}_details.json"
                details = {
                    "description": DESCRIPTIONS.get(name, "Audio classifier benchmark candidate."),
                    "model": row,
                    "training_protocol": report.get("protocol"),
                    "dataset": report.get("dataset"),
                    "selection_rule": report.get("selection_rule"),
                    "caveat": "Research benchmark results; not clinical validation.",
                }
                model_json.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
                mlflow.log_artifact(str(comparison_plot), artifact_path="comparison")
                mlflow.log_artifact(str(comparison_json), artifact_path="comparison")
                mlflow.log_artifact(str(model_json), artifact_path="model-details")
                history_plot = temp_path / f"{name}_training_curves.png"
                if _plot_training_history(name, folds, history_plot):
                    mlflow.log_artifact(str(history_plot), artifact_path="training")
                mlflow.log_dict({"folds": folds}, "training/fold_history.json")
                published += 1
                print(f"published {name}: run {run.info.run_id}")
    return published


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tracking-uri", default="http://localhost:5000")
    parser.add_argument("--force", action="store_true", help="publish another snapshot even if report hash exists")
    args = parser.parse_args()
    count = publish(args.tracking_uri, force=args.force)
    print(f"Published {count} model run(s) to MLflow experiment {EXPERIMENT!r}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
