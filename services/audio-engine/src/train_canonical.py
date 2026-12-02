"""LEGACY sidecar trainer: export an unselected 26-feature SVM candidate.

LEGACY: the ``.data`` sidecars this script reads are 44.1 kHz MFCCs, i.e. the
retired ``mfcc_mean_std_26_v1`` contract. Its artifacts are therefore stamped
v1 and the audio engine (contract ``mfcc_mean_std_26_2k_v2``) refuses them;
serving them would feed 2 kHz features to a model trained on 44.1 kHz ones.
Train deployable models from WAV audio with ``src/train_benchmark.py``.

Only ``train_kfold1..3`` are accepted.  This script never opens a test fold,
does not tune parameters, and does not claim a model-selection result.  It uses
the validated NumPy ``.data`` MFCC sidecars and the exact vectorizer used by the
Audio Engine.  The output is a candidate artifact, not a production promotion.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.preprocessor import (
    FEATURE_NAMES,
    N_FEATURES,
    N_MFCC,
    vectorize_mfcc_matrix,
)

# The sidecars were generated with the retired 44.1 kHz pipeline. These values
# describe the inputs this script really trains on; they are deliberately not
# the serving contract imported from the preprocessor.
SIDECAR_CONTRACT_VERSION = "mfcc_mean_std_26_v1"
SIDECAR_SAMPLE_RATE_HZ = 44_100
SIDECAR_N_FFT = 2_048
SIDECAR_HOP_LENGTH = 512

TRAIN_FOLDERS = {"train_kfold1", "train_kfold2", "train_kfold3"}
CLASS_TO_LABEL = {"normal": 0, "abnormal": 1}
CANDIDATE_ID = "svm_rbf_c1_mean_std_26_v1"
SVM_PARAMS = {
    "kernel": "rbf",
    "C": 1.0,
    "gamma": "scale",
    "probability": True,
    "class_weight": "balanced",
    "random_state": 42,
}
ONNX_PARITY_TOLERANCE = 1e-4


class TrainingDataError(ValueError):
    """Raised when training records violate exact-stem or MFCC requirements."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_mfcc_sidecar(path: Path) -> np.ndarray:
    """Load a NumPy ``.npy`` sidecar safely; do not guess encodings."""
    try:
        value = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise TrainingDataError(f"Cannot load NumPy MFCC sidecar {path}: {exc}") from exc
    if isinstance(value, np.lib.npyio.NpzFile):
        value.close()
        raise TrainingDataError(f"Expected one NumPy array, not an .npz archive: {path}")
    array = np.asarray(value)
    if array.ndim != 2 or array.shape[0] != N_MFCC or array.shape[1] == 0:
        raise TrainingDataError(
            f"Expected MFCC sidecar shape ({N_MFCC}, frames), got {array.shape}: {path}"
        )
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
        raise TrainingDataError(f"MFCC sidecar must contain finite numeric values: {path}")
    return array.astype(np.float32, copy=False)


def load_training_fold(
    dataset_root: Path, train_folder: str
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, dict[str, int]]]:
    """Load exact WAV/DATA stem matches from one confirmed training directory.

    Incomplete pairs are reported and excluded. Test directories, recursive
    scans, fuzzy matching, patient/session parsing, and filename interpretation
    are deliberately absent.
    """
    if train_folder not in TRAIN_FOLDERS:
        raise TrainingDataError(
            f"train_folder must be one of {sorted(TRAIN_FOLDERS)}; test data are never opened"
        )
    root = Path(dataset_root)
    fold_root = root / train_folder
    if not fold_root.is_dir():
        raise FileNotFoundError(f"Training fold does not exist: {fold_root}")

    vectors: list[np.ndarray] = []
    labels: list[int] = []
    manifest: list[dict[str, Any]] = []
    incomplete: dict[str, dict[str, int]] = {}

    for class_name, label in CLASS_TO_LABEL.items():
        class_dir = fold_root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected class directory does not exist: {class_dir}")
        indexed: dict[str, dict[str, Path]] = {}
        for path in class_dir.iterdir():
            if not path.is_file() or path.suffix.lower() not in {".wav", ".data"}:
                continue
            extension = path.suffix.lower()
            members = indexed.setdefault(path.stem, {})
            if extension in members:
                raise TrainingDataError(
                    f"Duplicate {extension} sidecar with exact base name {path.stem!r} in {class_dir}"
                )
            members[extension] = path

        missing_wav = sum(".wav" not in files for files in indexed.values())
        missing_data = sum(".data" not in files for files in indexed.values())
        incomplete[class_name] = {"missing_wav": missing_wav, "missing_data": missing_data}
        for base_name in sorted(indexed):
            members = indexed[base_name]
            if ".wav" not in members or ".data" not in members:
                continue
            sidecar = members[".data"]
            matrix = load_mfcc_sidecar(sidecar)
            vector = vectorize_mfcc_matrix(matrix)
            if vector.shape != (N_FEATURES,):
                raise TrainingDataError(
                    f"Vectorizer returned {vector.shape} for {sidecar}; expected ({N_FEATURES},)"
                )
            vectors.append(vector)
            labels.append(label)
            manifest.append(
                {
                    "fold": train_folder,
                    "class": class_name,
                    "base_name": base_name,
                    "label": label,
                    "wav_sha256": _sha256(members[".wav"]),
                    "data_sha256": _sha256(sidecar),
                }
            )

    y = np.asarray(labels, dtype=np.int64)
    X = np.asarray(vectors, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] != N_FEATURES or len(X) != len(y) or not len(y):
        raise TrainingDataError(
            f"No valid 26-feature WAV/DATA pairs found in {fold_root}; X={X.shape}, y={y.shape}"
        )
    if set(np.unique(y)) != {0, 1}:
        raise TrainingDataError("Training fold must contain both normal=0 and abnormal=1 records")
    if not np.isfinite(X).all():
        raise TrainingDataError("Training feature matrix contains NaN or infinite values")
    return X, y, manifest, incomplete


def make_pipeline(params: dict[str, Any] | None = None) -> Pipeline:
    """Create the single established RBF-SVM candidate with train-fit scaling."""
    config = {**SVM_PARAMS, **(params or {})}
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", SVC(**config)),
        ]
    )


def export_candidate(
    pipeline: Pipeline,
    X_parity: np.ndarray,
    output_dir: Path,
    *,
    train_folder: str,
    dataset_root: Path,
    training_manifest: list[dict[str, Any]],
    y: np.ndarray,
    params: dict[str, Any] | None = None,
    incomplete_by_class: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Export a candidate and verify its shape and sklearn/ONNX parity.

    The parity rows come from the training matrix and only test conversion
    equivalence.  No test fold is loaded and no validation score/model choice
    is made by this function.
    """
    import onnx
    import onnxruntime as ort
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    if train_folder not in TRAIN_FOLDERS:
        raise TrainingDataError("Candidate export accepts only train_kfold1..3")
    X = np.asarray(X_parity, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] != N_FEATURES or not len(X):
        raise FeatureContractErrorForTraining(
            f"Training/parity matrix must be non-empty (N, {N_FEATURES}), got {X.shape}"
        )
    if not np.isfinite(X).all():
        raise TrainingDataError("Parity feature matrix contains NaN or infinite values")
    y_values = np.asarray(y, dtype=np.int64).reshape(-1)
    if y_values.shape != (len(X),) or set(np.unique(y_values)) != {0, 1}:
        raise TrainingDataError("Export labels must align with X and contain both labels 0 and 1")
    if list(pipeline.named_steps) != ["scaler", "classifier"]:
        raise TrainingDataError("Export requires the complete scaler + classifier pipeline")
    if not isinstance(pipeline.named_steps["scaler"], StandardScaler):
        raise TrainingDataError("The exported pipeline must include a fitted StandardScaler")
    if not isinstance(pipeline.named_steps["classifier"], SVC):
        raise TrainingDataError("The canonical baseline candidate must be an SVC")
    if not hasattr(pipeline.named_steps["classifier"], "classes_"):
        raise TrainingDataError("Fit the StandardScaler + SVC pipeline before export")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "cardio_model_26_candidate.onnx"
    metadata_path = output_dir / "cardio_model_26_candidate.json"
    manifest_path = output_dir / "training_manifest.json"

    onnx_model = convert_sklearn(
        pipeline,
        initial_types=[("mfcc_vector", FloatTensorType([None, N_FEATURES]))],
        options={id(pipeline.named_steps["classifier"]): {"zipmap": False}},
        target_opset=17,
    )
    onnx.checker.check_model(onnx_model)
    model_path.write_bytes(onnx_model.SerializeToString())

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    if len(inputs) != 1 or inputs[0].name != "mfcc_vector":
        raise RuntimeError("Exported ONNX must have one input named mfcc_vector")
    if inputs[0].shape != [None, N_FEATURES] or inputs[0].type != "tensor(float)":
        raise RuntimeError(
            f"Exported ONNX input must be float32 [None, {N_FEATURES}], "
            f"got {inputs[0].type} {inputs[0].shape}"
        )
    output_names = [output.name for output in session.get_outputs()]
    if "probabilities" not in output_names:
        raise RuntimeError(f"Exported ONNX has no probabilities output: {output_names}")

    parity_rows = X[: min(32, len(X))]
    onnx_outputs = session.run(None, {inputs[0].name: parity_rows})
    probabilities = np.asarray(onnx_outputs[output_names.index("probabilities")])
    onnx_labels = np.asarray(onnx_outputs[output_names.index("label")]).reshape(-1)
    sklearn_probabilities = np.asarray(pipeline.predict_proba(parity_rows))
    sklearn_labels = np.asarray(pipeline.predict(parity_rows)).reshape(-1)
    probability_error = float(np.max(np.abs(probabilities - sklearn_probabilities)))
    label_agreement = float(np.mean(onnx_labels == sklearn_labels))
    if label_agreement != 1.0 or probability_error > ONNX_PARITY_TOLERANCE:
        raise RuntimeError(
            "sklearn/ONNX parity failed: "
            f"label_agreement={label_agreement}, max_probability_error={probability_error}"
        )

    digest = _sha256(model_path)
    metadata = {
        "model_version": digest[:12],
        "onnx_sha256": digest,
        "lifecycle": "candidate_unselected",
        "feature_contract_version": SIDECAR_CONTRACT_VERSION,
        "input_type": "mfcc_vector",
        "n_features": N_FEATURES,
        "feature_names": list(FEATURE_NAMES),
        "class_names": ["normal", "pathological"],
        "class_to_label": CLASS_TO_LABEL,
        "candidate_id": CANDIDATE_ID,
        "algorithm": "svm_rbf",
        "hyperparameters": {**SVM_PARAMS, **(params or {})},
        "training": {
            "dataset_source": "the explicitly selected training fold sidecars only",
            "train_folder": train_folder,
            "fold_protocol": None,
            "fold_protocol_status": "unconfirmed; candidate fit uses only the named train folder",
            "n_files": len(y),
            "n_normal": int(np.count_nonzero(y_values == 0)),
            "n_abnormal": int(np.count_nonzero(y_values == 1)),
            "seed": int((params or SVM_PARAMS).get("random_state", SVM_PARAMS["random_state"])),
            "validation_policy": "not run; no validation split is inferred",
            "validation_metric": None,
            "final_training_policy": None,
            "test_folds_used": False,
            "model_selection_complete": False,
            "selection_metric": None,
            "fold_protocol_confirmed": False,
            "validation_scope": "training fold only; candidate export performs no validation",
            "incomplete_pairs_by_class": incomplete_by_class or {},
        },
        "preprocessing": {
            "sample_rate_hz": SIDECAR_SAMPLE_RATE_HZ,
            "n_mfcc": N_MFCC,
            "n_fft": SIDECAR_N_FFT,
            "hop_length": SIDECAR_HOP_LENGTH,
            "window_policy": "complete recording; no fixed crop or manual zero padding",
            "pcm_normalization": "SoundFile float32 decoding; integer PCM scaled by decoder",
            "peak_normalization": False,
            "mono_policy": "arithmetic channel mean after PCM-to-float conversion",
            "mfcc_backend": "librosa.feature.mfcc; unspecified options use recorded Librosa defaults",
            "aggregation": "coefficient-wise mean then population std (ddof=0) over frames",
            "specification_note": (
                "44.1-kHz MFCC sidecars (retired v1 contract). Not servable by the "
                "2-kHz audio engine; use src/train_benchmark.py for deployable models."
            ),
        },
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "librosa", "scikit-learn", "skl2onnx", "onnxruntime")
        },
        "onnx": {
            "path": model_path.name,
            "sha256": digest,
            "input_name": inputs[0].name,
            "input_shape": inputs[0].shape,
            "outputs": [
                {"name": output.name, "shape": output.shape, "type": output.type}
                for output in session.get_outputs()
            ],
            "parity_rows_source": "training rows; conversion parity only, not model validation",
            "max_probability_error": probability_error,
            "label_agreement": label_agreement,
            "parity_tolerance": ONNX_PARITY_TOLERANCE,
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    manifest_path.write_text(
        json.dumps(
            {
                "feature_contract_version": SIDECAR_CONTRACT_VERSION,
                "dataset_root_label": str(Path(dataset_root)),
                "train_folder": train_folder,
                "incomplete_pairs_by_class": incomplete_by_class or {},
                "records": training_manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _log_candidate(metadata, model_path, metadata_path, manifest_path)
    return metadata


class FeatureContractErrorForTraining(TrainingDataError):
    """Training-side feature dimension error (kept distinct for clear messages)."""


def _log_candidate(
    metadata: dict[str, Any], model_path: Path, metadata_path: Path, manifest_path: Path
) -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if not tracking_uri:
        print("MLflow logging skipped: MLFLOW_TRACKING_URI is not configured")
        return
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("cardio-feature-contract-26")
    with mlflow.start_run(run_name=CANDIDATE_ID):
        mlflow.log_params(
            {
                "candidate_id": CANDIDATE_ID,
                "feature_contract_version": SIDECAR_CONTRACT_VERSION,
                "train_folder": metadata["training"]["train_folder"],
                "n_features": N_FEATURES,
                **metadata["hyperparameters"],
            }
        )
        mlflow.set_tag("lifecycle", "candidate_unselected")
        mlflow.log_dict(metadata, "model_metadata.json")
        for path in (model_path, metadata_path, manifest_path):
            mlflow.log_artifact(str(path), artifact_path="candidate")


def train_candidate(
    dataset_root: Path,
    train_folder: str,
    output_dir: Path,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit/export one fixed candidate using training records only."""
    X, y, manifest, incomplete = load_training_fold(dataset_root, train_folder)
    pipeline = make_pipeline(params)
    pipeline.fit(X, y)
    return export_candidate(
        pipeline,
        X,
        output_dir,
        train_folder=train_folder,
        dataset_root=Path(dataset_root),
        training_manifest=manifest,
        y=y,
        params=params,
        incomplete_by_class=incomplete,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit/export an unselected 26-feature SVM candidate from one training fold"
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--train-folder", choices=sorted(TRAIN_FOLDERS), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("models/candidates/svm_rbf_26")
    )
    args = parser.parse_args()
    metadata = train_candidate(args.dataset_root, args.train_folder, args.output_dir)
    print(json.dumps(metadata, indent=2))
    print("Candidate exported only; no validation, selection, or production promotion was performed.")


if __name__ == "__main__":
    main()
