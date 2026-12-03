"""Benchmark the classical models (Decision Tree, RBF-SVM, Random Forest, XGBoost)
on the official 3-fold protocol, then export them for the audio engine.

Protocol (fixes the leakage found in the audit):

* For each fold k, fit **only** on ``train_kfold{k}`` and score **once** on
  ``test_kfold{k}``. The union of the three training folds contains almost
  every test file, so it is never used for scoring.
* Inside the training fold: grid search with StratifiedGroupKFold(5) grouped by
  patient (PASCAL recordings of one patient never straddle the split), then
  out-of-fold probabilities with the best parameters -> operating threshold =
  best specificity at recall >= 0.80 (``selection.pick_threshold``).
* Report mean +/- std over the 3 test folds; select on mean pathological recall
  (the brief's metric), near-ties broken by specificity.
* Final model: the same search + OOF threshold on all recordings, refit, ONNX
  export, parity check, metadata accepted by ``inference.AudioEngine``.

Features come from the WAV files through ``preprocessor.prepare_signal`` (the
same code the audio engine serves), never from the ``.data`` sidecars.
``--contract v1`` recomputes the old 44.1 kHz features inline as a control run
so the sample-rate change can be measured on identical folds; v1 models are
never exported.

Usage (from services/audio-engine)::

    python -m src.train_benchmark --dataset ../../data/dset --export-dir ../../models
    python -m src.train_benchmark --dataset ../../data/dset --contract v1   # control, no export
    # only some models; per-fold results for tools/merge_benchmark.py, the default slot is not touched:
    python -m src.train_benchmark --dataset ../../data/dset --models random_forest,xgboost \
        --export-dir ../../models --runs-dir ../../models/classical_runs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.preprocessor import (
    FEATURE_CONTRACT_VERSION,
    FEATURE_NAMES,
    N_FEATURES,
    PREPROCESSING_CONTRACT,
    load_wav_bytes,
    prepare_signal,
    vectorize_mfcc_matrix,
)
from src.selection import RECALL_TARGET, binary_metrics, pick_threshold, select_winner

CLASS_NAMES = ["normal", "pathological"]
SEED = 42
INNER_SPLITS = 5
MODEL_NAMES = ("decision_tree", "svm_rbf", "random_forest", "xgboost")
TREE_ENSEMBLES = ("random_forest", "xgboost")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_folds(dataset: Path):
    """Read folds.csv; one row per (recording, fold, split)."""
    import pandas as pd

    folds = pd.read_csv(dataset / "folds.csv")
    required = {"name", "class", "label", "source", "patient_group", "fold", "split"}
    missing = required - set(folds.columns)
    if missing:
        raise ValueError(f"folds.csv is missing columns {sorted(missing)}")
    # Two PASCAL names exist under both classes as different recordings, so a
    # recording is identified by class + name, not by name alone.
    folds["key"] = folds["class"] + "/" + folds["name"]
    return folds


def recordings_table(folds):
    """One row per unique recording (key, label, source, patient_group)."""
    return (
        folds.drop_duplicates("key")[["key", "class", "name", "label", "source", "patient_group"]]
        .sort_values("key")
        .reset_index(drop=True)
    )


def _v1_features(payload: bytes) -> np.ndarray:
    """The previous 44.1 kHz contract (mfcc_mean_std_26_v1), for the control run only."""
    import librosa

    signal, sr = load_wav_bytes(payload)
    if sr != 44_100:
        signal = librosa.resample(y=signal, orig_sr=sr, target_sr=44_100).astype(np.float32)
    mfcc = librosa.feature.mfcc(y=signal, sr=44_100, n_mfcc=13, n_fft=2048, hop_length=512)
    return vectorize_mfcc_matrix(mfcc)


def _v2_features(payload: bytes) -> np.ndarray:
    return prepare_signal(payload)["mfcc_vector"]


EXTRACTORS: dict[str, tuple[str, Callable[[bytes], np.ndarray]]] = {
    "v2": (FEATURE_CONTRACT_VERSION, _v2_features),
    "v1": ("mfcc_mean_std_26_v1", _v1_features),
}


def build_features(dataset: Path, recordings, contract: str) -> np.ndarray:
    """Compute (or load cached) feature vectors aligned with ``recordings``."""
    contract_id, extractor = EXTRACTORS[contract]
    cache = dataset / f"features_{contract_id}.npz"
    keys = recordings["key"].tolist()
    if cache.exists():
        cached = np.load(cache, allow_pickle=False)
        if cached["keys"].tolist() == keys:
            print(f"features: loaded {cache.name}")
            return cached["X"]
    started = time.time()
    rows = []
    for i, key in enumerate(keys, 1):
        rows.append(extractor((dataset / "wav" / f"{key}.wav").read_bytes()))
        if i % 500 == 0:
            print(f"features: {i}/{len(keys)} ({time.time() - started:.0f}s)", flush=True)
    X = np.stack(rows).astype(np.float32)
    if X.shape != (len(keys), N_FEATURES) or not np.isfinite(X).all():
        raise ValueError(f"bad feature matrix {X.shape}")
    np.savez_compressed(cache, X=X, keys=np.array(keys))
    print(f"features: {len(keys)} recordings in {time.time() - started:.0f}s -> {cache.name}")
    return X


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def make_estimator(name: str):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    if name == "decision_tree":
        clf = DecisionTreeClassifier(class_weight="balanced", random_state=SEED)
    elif name == "svm_rbf":
        clf = SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=SEED)
    elif name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        # n_jobs=1: the grid search already runs candidates in parallel.
        clf = RandomForestClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced",
                                     random_state=SEED, n_jobs=1)
    elif name == "xgboost":
        from xgboost import XGBClassifier

        # base_score fixed at 0.5: xgboost >= 2 otherwise estimates an intercept
        # that the ONNX converter does not reproduce exactly.
        clf = XGBClassifier(n_estimators=300, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                            base_score=0.5, eval_metric="logloss", random_state=SEED, n_jobs=1)
    else:
        raise ValueError(name)
    if name in TREE_ENSEMBLES:
        # Trees do not need scaling, and a float32 scaler in ONNX can flip a split
        # near its threshold (measured: up to 0.07 probability error over 300 trees).
        return Pipeline([("classifier", clf)])
    # The scaler is a no-op for the single tree but keeps one export path for DT and SVM.
    return Pipeline([("scaler", StandardScaler()), ("classifier", clf)])


PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "decision_tree": {
        "classifier__max_depth": [3, 5, 8, None],
        "classifier__min_samples_leaf": [1, 5, 20],
    },
    "svm_rbf": {
        "classifier__C": [0.3, 1.0, 3.0, 10.0],
        "classifier__gamma": ["scale", 0.01, 0.03, 0.1],
    },
    "random_forest": {
        "classifier__max_depth": [None, 12],
        "classifier__min_samples_leaf": [1, 5],
    },
    "xgboost": {
        "classifier__max_depth": [3, 5],
        "classifier__learning_rate": [0.05, 0.1],
        # About 3.4 normal recordings per pathological one: let the search decide the weighting.
        "classifier__scale_pos_weight": [1.0, 3.0],
    },
}


def fit_with_oof_threshold(name: str, X: np.ndarray, y: np.ndarray, groups: np.ndarray):
    """Grouped grid search + OOF threshold, all inside the given training rows.

    Returns (fitted_estimator, best_params, threshold, oof_auc). Nothing outside
    X/y/groups is touched, so callers decide what counts as training data.
    """
    from sklearn.base import clone
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict

    counts = np.bincount(np.asarray(y, dtype=int), minlength=2)
    if counts.min() < INNER_SPLITS:
        raise ValueError(
            f"{name}: training data has {counts[0]} normal / {counts[1]} pathological recordings; "
            f"each class needs at least {INNER_SPLITS} for the grouped inner cross-validation"
        )
    inner = StratifiedGroupKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SEED)
    search = GridSearchCV(
        make_estimator(name), PARAM_GRIDS[name], scoring="roc_auc", cv=inner, n_jobs=-1, refit=False
    )
    search.fit(X, y, groups=groups)
    best = make_estimator(name).set_params(**search.best_params_)
    oof = cross_val_predict(clone(best), X, y, groups=groups, cv=inner, method="predict_proba", n_jobs=-1)[:, 1]
    threshold = pick_threshold(y, oof, min_recall=RECALL_TARGET)
    best.fit(X, y)
    return best, dict(search.best_params_), threshold, float(roc_auc_score(y, oof))


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
def run_folds(folds, recordings, X: np.ndarray, contract: str, mlflow,
              names: tuple[str, ...] = MODEL_NAMES) -> dict[str, Any]:
    index = {key: i for i, key in enumerate(recordings["key"])}
    results: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    for k in (1, 2, 3):
        tr_keys = folds[(folds.fold == k) & (folds.split == "train")]["key"].unique()
        te_keys = folds[(folds.fold == k) & (folds.split == "test")]["key"].unique()
        overlap = set(tr_keys) & set(te_keys)
        if overlap:
            raise ValueError(f"fold {k}: {len(overlap)} recordings in both train and test")
        tr = np.array([index[key] for key in tr_keys])
        te = np.array([index[key] for key in te_keys])
        y = recordings["label"].to_numpy()
        groups = recordings["patient_group"].to_numpy()
        sources = recordings["source"].to_numpy()
        for name in names:
            started = time.time()
            model, params, thr, oof_auc = fit_with_oof_threshold(name, X[tr], y[tr], groups[tr])
            p_test = model.predict_proba(X[te])[:, 1]
            metrics = binary_metrics(y[te], p_test, thr)
            per_source = {}
            for src in sorted(set(sources[te])):
                mask = (sources[te] == src) & (y[te] == 1)
                if mask.sum():
                    per_source[src] = {"n_pathological": int(mask.sum()),
                                       "recall": float((p_test[mask] >= thr).mean())}
            row = {"fold": k, "params": params, "oof_roc_auc": oof_auc,
                   "n_train": int(len(tr)), "n_test": int(len(te)),
                   "per_source_recall": per_source, **metrics}
            results[name].append(row)
            print(f"[{contract}] fold {k} {name:13s} recall={metrics['recall_pathological']:.3f} "
                  f"spec={metrics['specificity']:.3f} auc={metrics['roc_auc']:.3f} thr={thr:.3f} "
                  f"({time.time() - started:.0f}s) {params}", flush=True)
            if mlflow is not None:
                with mlflow.start_run(run_name=f"{name}-fold{k}-{contract}"):
                    mlflow.set_tags({"model": name, "fold": k, "contract": EXTRACTORS[contract][0]})
                    mlflow.log_params({**{key.split("__")[-1]: v for key, v in params.items()},
                                       "fold": k, "n_train": len(tr), "n_test": len(te),
                                       "recall_target": RECALL_TARGET})
                    mlflow.log_metrics({key: float(v) for key, v in metrics.items()
                                        if isinstance(v, (int, float)) and np.isfinite(v)}
                                       | {"oof_roc_auc": oof_auc})
                    mlflow.log_dict({"per_source_recall": per_source,
                                     "confusion": {c: metrics[c] for c in ("tp", "fn", "fp", "tn")}},
                                    "fold_details.json")
    summary = {}
    for name, rows in results.items():
        summary[name] = {}
        for metric in ("recall_pathological", "specificity", "precision_pathological",
                       "f1_pathological", "balanced_accuracy", "roc_auc", "threshold"):
            values = np.array([r[metric] for r in rows], dtype=float)
            summary[name][f"{metric}_mean"] = float(values.mean())
            summary[name][f"{metric}_std"] = float(values.std(ddof=0))
        summary[name]["recall_mean"] = summary[name]["recall_pathological_mean"]
    return {"folds": results, "summary": summary}


def markdown_table(contract: str, summary: dict[str, Any]) -> str:
    def cell(name, metric):
        s = summary[name]
        return f"{s[metric + '_mean']:.3f} ± {s[metric + '_std']:.3f}"
    lines = [f"Contract `{EXTRACTORS[contract][0]}` (3-fold test, mean ± std)", "",
             "| Model | Recall (pathological) | Specificity | Precision | F1 | ROC-AUC | Threshold |",
             "|---|---|---|---|---|---|---|"]
    for name in summary:
        lines.append(f"| {name} | {cell(name, 'recall_pathological')} | {cell(name, 'specificity')} | "
                     f"{cell(name, 'precision_pathological')} | {cell(name, 'f1_pathological')} | "
                     f"{cell(name, 'roc_auc')} | {cell(name, 'threshold')} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def _jsonable(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def write_fold_runs(runs_dir: Path, contract_id: str, folds_by_model: dict[str, list[dict[str, Any]]]) -> None:
    """One JSON per (model, fold), the format tools/merge_benchmark.py summarises."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in folds_by_model.items():
        for row in rows:
            out = {"model": name, "contract": contract_id, **row,
                   "params": {k.split("__")[-1]: _jsonable(v) for k, v in row["params"].items()}}
            path = runs_dir / f"{name}_fold{row['fold']}.json"
            path.write_text(json.dumps(out, indent=2, default=_jsonable) + "\n", encoding="utf-8")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _register_xgboost_converter() -> None:
    """Teach skl2onnx to convert an XGBClassifier inside a scikit-learn Pipeline."""
    from onnxmltools.convert.xgboost.operator_converters.XGBoost import convert_xgboost
    from skl2onnx import update_registered_converter
    from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes
    from xgboost import XGBClassifier

    update_registered_converter(
        XGBClassifier, "XGBoostXGBClassifier", calculate_linear_classifier_output_shapes, convert_xgboost,
        options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
    )


def export_model(model, name: str, threshold: float, summary: dict[str, float], params: dict[str, Any],
                 X_all: np.ndarray, n_records: int, out_dir: Path, lifecycle: str) -> dict[str, Any]:
    """Write cardio_model_26.{onnx,json} accepted by inference.AudioEngine."""
    import onnx
    import onnxruntime as ort
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    out_dir.mkdir(parents=True, exist_ok=True)
    if name == "xgboost":
        _register_xgboost_converter()
    onnx_model = convert_sklearn(
        model,
        initial_types=[("mfcc_vector", FloatTensorType([None, N_FEATURES]))],
        options={id(model.named_steps["classifier"]): {"zipmap": False}},
        target_opset={"": 17, "ai.onnx.ml": 3} if name == "xgboost" else 17,
    )
    onnx.checker.check_model(onnx_model)
    onnx_path = out_dir / "cardio_model_26.onnx"
    onnx_path.write_bytes(onnx_model.SerializeToString())

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    names = [o.name for o in session.get_outputs()]
    probe = X_all[: min(512, len(X_all))]
    onnx_p = session.run(None, {"mfcc_vector": probe})[names.index("probabilities")][:, 1]
    sk_p = model.predict_proba(probe)[:, 1]
    max_err = float(np.max(np.abs(onnx_p - sk_p)))
    agreement = float(np.mean((onnx_p >= threshold) == (sk_p >= threshold)))
    if max_err > 1e-4 or agreement < 0.995:
        raise RuntimeError(f"ONNX parity failed for {name}: max_err={max_err} agreement={agreement}")

    sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    meta = {
        "model_version": f"{name}_{sha[:12]}",
        "lifecycle": lifecycle,
        "candidate": f"{name}_{FEATURE_CONTRACT_VERSION}",
        "algorithm": name,
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "input_type": "mfcc_vector",
        "output_type": "probabilities",
        "n_features": N_FEATURES,
        "feature_names": list(FEATURE_NAMES),
        "class_names": CLASS_NAMES,
        "threshold": round(float(threshold), 6),
        "pathological_recall": round(summary["recall_pathological_mean"], 4),
        "pathological_precision": round(summary["precision_pathological_mean"], 4),
        "specificity": round(summary["specificity_mean"], 4),
        "selection_metric": "mean pathological recall over the 3 official test folds "
                            f"(tie tolerance 0.02 -> specificity); threshold = best specificity "
                            f"at OOF recall >= {RECALL_TARGET}",
        "cv_metrics": {key: round(v, 4) for key, v in summary.items()},
        "hyperparameters": {key.split("__")[-1]: _jsonable(v) for key, v in params.items()},
        "preprocessing": PREPROCESSING_CONTRACT,
        "training": {
            "protocol": "official 3-fold: fit on train_kfoldK, score once on test_kfoldK; "
                        "inner StratifiedGroupKFold(5) by patient for search and OOF threshold",
            "final_fit": "all recordings (grouped 5-fold search + OOF threshold), refit on all",
            "n_records": n_records,
            "seed": SEED,
            "git_sha": _git_sha(),
            "test_folds_used_for_tuning": False,
        },
        "onnx": {"input_name": "mfcc_vector", "input_shape": [None, N_FEATURES],
                 "opset": 17, "parity_rows": int(len(probe)),
                 "max_probability_error": max_err, "decision_agreement": agreement},
        "onnx_sha256": sha,
        "notes": "Research model trained on PhysioNet 2016 + PASCAL; not clinically validated.",
    }
    (out_dir / "cardio_model_26.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Classical-model benchmark on the official 3-fold protocol")
    parser.add_argument("--dataset", type=Path, required=True, help="folder with folds.csv and wav/")
    parser.add_argument("--contract", choices=sorted(EXTRACTORS), default="v2")
    parser.add_argument("--export-dir", type=Path, default=None,
                        help="models/ folder; the winner goes to cardio_model_26.*, both models to variants/<name>/")
    parser.add_argument("--report", type=Path, default=None, help="JSON benchmark report path")
    parser.add_argument("--models", default=",".join(MODEL_NAMES),
                        help=f"comma-separated subset of {', '.join(MODEL_NAMES)}")
    parser.add_argument("--runs-dir", type=Path, default=None,
                        help="write one JSON per (model, fold) here, for tools/merge_benchmark.py")
    args = parser.parse_args()
    names = tuple(n.strip() for n in args.models.split(",") if n.strip())
    unknown = sorted(set(names) - set(MODEL_NAMES))
    if unknown or not names:
        raise SystemExit(f"unknown model(s) {unknown}; choose from {', '.join(MODEL_NAMES)}")
    subset = set(names) != set(MODEL_NAMES)
    warnings.filterwarnings("ignore", category=FutureWarning)

    mlflow = None
    try:
        import mlflow as _mlflow

        _mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
        _mlflow.set_experiment("audio-benchmark")
        mlflow = _mlflow
    except Exception as exc:  # tracking is evidence, not a precondition
        print(f"MLflow unavailable ({exc}); continuing without tracking")

    folds = load_folds(args.dataset)
    recordings = recordings_table(folds)
    X = build_features(args.dataset, recordings, args.contract)
    bench = run_folds(folds, recordings, X, args.contract, mlflow, names)
    if args.runs_dir is not None:
        write_fold_runs(args.runs_dir, EXTRACTORS[args.contract][0], bench["folds"])
    table = markdown_table(args.contract, bench["summary"])
    print("\n" + table + "\n")

    winner = select_winner(bench["summary"])
    report = {"contract": EXTRACTORS[args.contract][0], "winner": winner,
              "recall_target": RECALL_TARGET, **bench, "table_markdown": table}

    if args.export_dir is not None:
        if args.contract != "v2":
            raise SystemExit("Only the canonical v2 contract can be exported")
        y = recordings["label"].to_numpy()
        groups = recordings["patient_group"].to_numpy()
        exported = {}
        for name in names:
            model, params, thr, oof_auc = fit_with_oof_threshold(name, X, y, groups)
            meta = export_model(model, name, thr, bench["summary"][name], params, X, len(y),
                                args.export_dir / "variants" / name,
                                "selected" if name == winner and not subset else "benchmark_variant")
            exported[name] = {"threshold": thr, "oof_roc_auc": oof_auc, "onnx_sha256": meta["onnx_sha256"]}
            print(f"exported {name}: thr={thr:.3f} oof_auc={oof_auc:.3f} sha={meta['onnx_sha256'][:12]}")
        report["exported"] = exported
        if subset:
            # Selection across every model happens in tools/merge_benchmark.py;
            # a partial run never replaces the served default.
            print("subset run: default model unchanged; merge with tools/merge_benchmark.py")
        else:
            for suffix in ("onnx", "json"):
                src = args.export_dir / "variants" / winner / f"cardio_model_26.{suffix}"
                (args.export_dir / f"cardio_model_26.{suffix}").write_bytes(src.read_bytes())
            print(f"default model -> {args.export_dir / 'cardio_model_26.onnx'} ({winner})")
        if mlflow is not None and not subset:
            with mlflow.start_run(run_name=f"selected-{winner}"):
                mlflow.set_tags({"model": winner, "stage": "selection"})
                mlflow.log_metrics({k: v for k, v in bench["summary"][winner].items() if np.isfinite(v)})
                mlflow.log_artifact(str(args.export_dir / "cardio_model_26.onnx"), artifact_path="model")
                mlflow.log_artifact(str(args.export_dir / "cardio_model_26.json"), artifact_path="model")

    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"report -> {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
