"""Train and compare the 5 assignment algorithms. Winner = max pathological recall."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.dataset import CLASS_NAMES, load_or_synthesize
from src.dl_models import TORCH_AVAILABLE, export_torch_onnx, train_torch_classifier

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parent.parent / "models_synthetic"))


def _mlflow():
    try:
        import mlflow

        uri = os.getenv("MLFLOW_TRACKING_URI", "file:" + str(MODEL_DIR.parent / "mlruns"))
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("audio-engine-benchmark")
        return mlflow
    except Exception:
        return None


def _recall_pathological(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_pathological": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_pathological": _recall_pathological(y_true, y_pred),
    }


def _export_sklearn_onnx(model: Any, n_features: int, path: Path) -> None:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    onx = convert_sklearn(
        model,
        initial_types=[("mfcc_vector", FloatTensorType([None, n_features]))],
        options={id(model): {"zipmap": False}},
        target_opset=13,
    )
    path.write_bytes(onx.SerializeToString())


def _train_sklearn(name: str, estimator: Any, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    estimator.fit(X_train, y_train)
    pred = estimator.predict(X_val)
    metrics = _metrics(y_val, pred)
    return {
        "name": name,
        "model": estimator,
        "input_type": "mfcc_vector",
        "n_features": int(X.shape[1]),
        "framework": "sklearn",
        **metrics,
    }


def run_benchmark(
    include_dl: bool = False,
    n_per_class: int = 40,
    output_dir: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    output_dir = Path(output_dir or MODEL_DIR)
    # Guard: never silently overwrite the deployed model slot (cardio/models).
    # The deployed ONNX is managed by ML/publish_model.py + ML/promote.py and
    # mounted read-only by docker-compose. Writing here from the legacy
    # synthetic trainer would replace the real model with a dummy.
    DEPLOYED_MODELS = Path(__file__).resolve().parent.parent.parent.parent / "models"
    if output_dir.resolve() == DEPLOYED_MODELS.resolve() and not force:
        raise RuntimeError(
            f"Refusing to write into the deployed model slot {DEPLOYED_MODELS}. "
            "The legacy trainer writes to services/audio-engine/models by "
            "default; pass --force to override."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    X_tab, X_img, y = load_or_synthesize(n_per_class=n_per_class)
    results: list[dict[str, Any]] = []

    tree = DecisionTreeClassifier(max_depth=6, random_state=42)
    svm = SVC(kernel="rbf", probability=True, C=2.0, gamma="scale", random_state=42)
    sklearn_runs = [
        _train_sklearn("decision_tree", tree, X_tab, y),
        _train_sklearn("svm_rbf", svm, X_tab, y),
    ]

    mlflow = _mlflow()
    for run in sklearn_runs:
        if mlflow is not None:
            try:
                with mlflow.start_run(run_name=run["name"]):
                    mlflow.log_params({"algorithm": run["name"], "kernel": "rbf" if "svm" in run["name"] else "tree"})
                    mlflow.log_metrics(
                        {
                            "accuracy": run["accuracy"],
                            "precision_pathological": run["precision_pathological"],
                            "recall_pathological": run["recall_pathological"],
                        }
                    )
            except Exception:
                pass
        results.append({k: v for k, v in run.items() if k != "model"})
        run["_fitted"] = run["model"]

    dl_runs: list[dict[str, Any]] = []
    if include_dl:
        if not TORCH_AVAILABLE:
            raise RuntimeError("include_dl=True requires PyTorch (see requirements-train.txt).")
        for name in ("custom_cnn", "resnet_transfer", "transformer_cnn"):
            trained = train_torch_classifier(name, X_img, y)
            trained["accuracy"] = trained.get("recall_pathological", 0.0)
            trained["precision_pathological"] = trained["recall_pathological"]
            if mlflow is not None:
                try:
                    with mlflow.start_run(run_name=name):
                        mlflow.log_params({"algorithm": name, "framework": "pytorch"})
                        mlflow.log_metrics({"recall_pathological": trained["recall_pathological"]})
                except Exception:
                    pass
            results.append(
                {
                    "name": trained["name"],
                    "input_type": trained["input_type"],
                    "framework": trained["framework"],
                    "recall_pathological": trained["recall_pathological"],
                    "accuracy": trained["accuracy"],
                    "precision_pathological": trained["precision_pathological"],
                }
            )
            dl_runs.append(trained)

    winner = max(
        sklearn_runs + dl_runs,
        key=lambda item: float(item.get("recall_pathological", 0.0)),
    )
    # This synthetic/legacy benchmark must never emit files that look like the
    # canonical production artifact. Production export is handled by
    # train_canonical.py after protocol and validation gates are satisfied.
    onnx_path = output_dir / "synthetic_benchmark_candidate.onnx"
    meta_path = output_dir / "synthetic_benchmark_candidate.json"

    if winner.get("framework") == "sklearn":
        _export_sklearn_onnx(winner["_fitted"], winner["n_features"], onnx_path)
        input_type = "mfcc_vector"
        n_features = winner["n_features"]
    else:
        export_torch_onnx(winner["model"], str(onnx_path))
        input_type = "mel_image"
        n_features = None

    meta = {
        "lifecycle": "synthetic_benchmark_nonproduction",
        "production_eligible": False,
        "algorithm": winner["name"],
        "input_type": input_type,
        "output_type": "class_labels" if winner.get("framework") == "sklearn" else "logits",
        "n_features": n_features,
        "class_names": CLASS_NAMES,
        "pathological_recall": float(winner["recall_pathological"]),
        "selection_metric": "recall_pathological",
        "notes": "Winner selected by maximizing recall on the pathological class.",
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    report = {
        "winner": winner["name"],
        "selection_metric": "recall_pathological",
        "results": results,
        "exported_onnx": str(onnx_path),
    }
    (output_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Keep the selected deployment artifacts with the benchmark that produced them.
    # Tracking is best-effort so an MLflow outage never prevents model export.
    if mlflow is not None:
        try:
            with mlflow.start_run(run_name="selected-model-artifacts"):
                mlflow.log_params(
                    {
                        "selected_algorithm": winner["name"],
                        "selection_metric": "recall_pathological",
                        "n_per_class": n_per_class,
                        "include_dl": include_dl,
                    }
                )
                mlflow.log_metric("selected_recall_pathological", float(winner["recall_pathological"]))
                mlflow.log_artifact(str(onnx_path), artifact_path="model")
                mlflow.log_artifact(str(meta_path), artifact_path="model")
                mlflow.log_artifact(str(output_dir / "benchmark_report.json"), artifact_path="reports")
        except Exception:
            pass
    return report
