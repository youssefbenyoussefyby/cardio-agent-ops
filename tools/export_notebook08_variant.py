"""LEGACY (contract mfcc_mean_std_26_v1, 44.1 kHz): the audio engine now serves
mfcc_mean_std_26_2k_v2 and rejects artifacts from this tool. Train and export
with services/audio-engine/src/train_benchmark.py instead. Kept for provenance.

Convert Notebook 08's saved sklearn pipeline into an Audio Engine variant.

The export remains a candidate. It is written only inside
models_variants/cardioagent_notebook08_output and never replaces models/.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnx
import onnxruntime as ort
import sklearn
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType


ROOT = Path(__file__).resolve().parents[1]
VARIANT_DIR = ROOT / "models_variants" / "cardioagent_notebook08_output"
JOBLIB_PATH = VARIANT_DIR / "cardio_svm_pipeline.joblib"
TRAINING_METADATA_PATH = VARIANT_DIR / "model_metadata.json"
TRAINING_MANIFEST_PATH = VARIANT_DIR / "final_manifest.json"
ONNX_PATH = VARIANT_DIR / "cardio_model_26.onnx"
SERVING_METADATA_PATH = VARIANT_DIR / "cardio_model_26.json"
REPORT_PATH = VARIANT_DIR / "onnx_conversion_report.json"

N_FEATURES = 26
FEATURE_CONTRACT_VERSION = "mfcc_mean_std_26_v1"
FEATURE_NAMES = [
    *(f"mfcc_{index}_mean" for index in range(1, 14)),
    *(f"mfcc_{index}_std" for index in range(1, 14)),
]
THRESHOLD = 0.5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_input_manifest() -> dict[str, Any]:
    manifest = json.loads(TRAINING_MANIFEST_PATH.read_text(encoding="utf-8"))
    artifacts = manifest.get("artifacts", {})
    for path in (JOBLIB_PATH, TRAINING_METADATA_PATH):
        expected = artifacts.get(path.name, {}).get("sha256")
        if not expected:
            raise ValueError(f"No SHA-256 recorded for input artifact: {path.name}")
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}: {actual} != {expected}")
    return manifest


def main() -> None:
    if not all(path.is_file() for path in (JOBLIB_PATH, TRAINING_METADATA_PATH, TRAINING_MANIFEST_PATH)):
        raise FileNotFoundError(
            "Expected Notebook 08 outputs in "
            f"{VARIANT_DIR}: cardio_svm_pipeline.joblib, model_metadata.json, final_manifest.json"
        )

    input_manifest = verify_input_manifest()
    training_metadata = json.loads(TRAINING_METADATA_PATH.read_text(encoding="utf-8"))
    if training_metadata.get("feature_count") != N_FEATURES:
        raise ValueError("Notebook 08 artifact does not declare the 26-feature contract")
    if training_metadata.get("model_config", {}).get("C") != 1.0:
        raise ValueError("Expected the Notebook 08 SVM candidate with C=1.0")

    trained_sklearn_version = str(training_metadata.get("sklearn_version", "unknown"))
    if trained_sklearn_version != sklearn.__version__:
        warnings.warn(
            "The Joblib artifact was trained with scikit-learn "
            f"{trained_sklearn_version}, but export uses {sklearn.__version__}. "
            "The conversion parity check is required before using this variant.",
            RuntimeWarning,
        )

    # Joblib uses pickle internally. Load only after validating the supplied
    # Notebook 08 manifest hashes above.
    pipeline = joblib.load(JOBLIB_PATH)
    if not hasattr(pipeline, "named_steps") or not {"scaler", "classifier"}.issubset(pipeline.named_steps):
        raise TypeError("Expected a StandardScaler + SVC sklearn Pipeline")
    scaler = pipeline.named_steps["scaler"]
    classifier = pipeline.named_steps["classifier"]
    if getattr(pipeline, "n_features_in_", None) != N_FEATURES:
        raise ValueError(f"Expected {N_FEATURES} input features, got {getattr(pipeline, 'n_features_in_', None)}")
    if classifier.get_params().get("kernel") != "rbf" or classifier.get_params().get("C") != 1.0:
        raise ValueError("Loaded SVC parameters do not match the expected RBF, C=1.0 candidate")
    if not np.array_equal(np.asarray(classifier.classes_), np.asarray([0, 1])):
        raise ValueError(f"Expected class order [0, 1], got {classifier.classes_!r}")

    onnx_model = convert_sklearn(
        pipeline,
        initial_types=[("mfcc_vector", FloatTensorType([None, N_FEATURES]))],
        options={id(classifier): {"zipmap": False}},
        target_opset=17,
    )
    onnx.checker.check_model(onnx_model)
    ONNX_PATH.write_bytes(onnx_model.SerializeToString())

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    if model_input.name != "mfcc_vector" or model_input.shape != [None, N_FEATURES] or model_input.type != "tensor(float)":
        raise ValueError(
            "Audio Engine input contract mismatch: "
            f"{model_input.name} {model_input.shape} {model_input.type}"
        )

    # Reconstruct real training support rows from the fitted scaler/SVC. This
    # checks serialization parity without needing the raw training arrays.
    support_rows = scaler.inverse_transform(classifier.support_vectors_[: min(128, len(classifier.support_vectors_))])
    parity_X = np.asarray(support_rows, dtype=np.float32)
    sklearn_probabilities = np.asarray(pipeline.predict_proba(parity_X), dtype=np.float32)
    output_names = [output.name for output in session.get_outputs()]
    runtime_outputs = session.run(None, {model_input.name: parity_X})
    probability_candidates = [
        np.asarray(value, dtype=np.float32)
        for value in runtime_outputs
        if isinstance(value, np.ndarray) and value.ndim == 2 and value.shape == (len(parity_X), 2)
    ]
    if not probability_candidates:
        raise ValueError(f"Could not find ONNX [N,2] probabilities; outputs={output_names}")
    onnx_probabilities = probability_candidates[-1]
    max_probability_error = float(np.max(np.abs(sklearn_probabilities - onnx_probabilities)))
    parity_passed = bool(np.allclose(sklearn_probabilities, onnx_probabilities, rtol=1e-4, atol=1e-5))
    if not parity_passed:
        raise ValueError(f"Sklearn/ONNX parity failed: max probability error={max_probability_error}")

    model_hash = sha256(ONNX_PATH)
    model_metadata = {
        "model_version": model_hash[:12],
        "lifecycle": "candidate_unselected",
        "candidate_id": "notebook08_union_svm_rbf_c1_26",
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "algorithm": "svm_rbf",
        "input_type": "mfcc_vector",
        "output_type": "probabilities",
        "n_features": N_FEATURES,
        "feature_names": FEATURE_NAMES,
        "class_names": ["normal", "pathological"],
        "threshold": THRESHOLD,
        "onnx_sha256": model_hash,
        "preprocessing": {
            "sample_rate_hz": 44100,
            "n_mfcc": 13,
            "n_fft": 2048,
            "hop_length": 512,
            "window_policy": "complete recording; no fixed crop or manual zero padding",
            "pcm_normalization": "SoundFile float32 decode; integer PCM scaled by decoder",
            "peak_normalization": False,
            "mono_policy": "arithmetic channel mean after PCM-to-float conversion",
            "aggregation": "coefficient-wise mean then population std (ddof=0) over frames",
        },
        "training": {
            "candidate_id": "notebook08_union_svm_rbf_c1_26",
            "model_selection_complete": False,
            "selection_metric": None,
            "threshold_source": "fixed exploratory value 0.5",
            "train_samples": training_metadata.get("final_training_samples"),
            "training_method": training_metadata.get("final_training_method"),
            "test_folds_used_for_tuning": False,
            "test_folds_used_for_evaluation": True,
            "protocol_status": "exploratory; official fold protocol and criterion unconfirmed",
        },
        "hyperparameters": training_metadata.get("model_config", {}),
        "versions": {
            "training_sklearn": trained_sklearn_version,
            "export_sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "skl2onnx": __import__("skl2onnx").__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
        },
        "onnx": {
            "path": ONNX_PATH.name,
            "input_name": model_input.name,
            "input_shape": model_input.shape,
            "probability_output_names": output_names,
            "parity_source": "up to 128 fitted SVM support vectors reconstructed through the scaler",
            "parity_rows": int(len(parity_X)),
            "parity_passed": parity_passed,
            "max_probability_error": max_probability_error,
        },
        "exploratory_evaluation_summary": training_metadata.get("cross_validation", {}),
        "source_manifest_sha256": sha256(TRAINING_MANIFEST_PATH),
    }
    SERVING_METADATA_PATH.write_text(json.dumps(model_metadata, indent=2), encoding="utf-8")

    report = {
        "status": "SUCCESS",
        "onnx_exported": True,
        "onnx_checked": True,
        "runtime_tested": True,
        "parity_passed": parity_passed,
        "max_probability_error": max_probability_error,
        "parity_rows": int(len(parity_X)),
        "input_name": model_input.name,
        "input_shape": model_input.shape,
        "onnx_sha256": model_hash,
        "training_manifest_verified": True,
        "manifest_artifacts_checked": list(input_manifest["artifacts"]),
        "serving_files": [ONNX_PATH.name, SERVING_METADATA_PATH.name],
        "lifecycle": "candidate_unselected",
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved candidate ONNX: {ONNX_PATH}")
    print(f"Saved serving metadata: {SERVING_METADATA_PATH}")


if __name__ == "__main__":
    main()
