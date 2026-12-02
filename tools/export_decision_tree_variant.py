"""LEGACY (contract mfcc_mean_std_26_v1, 44.1 kHz): the audio engine now serves
mfcc_mean_std_26_2k_v2 and rejects artifacts from this tool. Train and export
with services/audio-engine/src/train_benchmark.py instead. Kept for provenance.

Export the supplied Decision Tree joblib candidate to the service ONNX contract.

This preserves the source candidate and writes a matching ONNX/JSON pair beside it.
The candidate remains exploratory; metadata does not establish an official protocol.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parents[1]
VARIANT_DIR = ROOT / "models_variants" / "decision_tree_legacy"
MODEL_SOURCE = VARIANT_DIR / "cardio_decision_tree_pipeline.joblib"
METADATA_SOURCE = VARIANT_DIR / "cardio_decision_tree_metadata.json"
ONNX_PATH = VARIANT_DIR / "cardio_model_26.onnx"
METADATA_PATH = VARIANT_DIR / "cardio_model_26.json"
FEATURE_NAMES = [
    *(f"mfcc_{index}_mean" for index in range(1, 14)),
    *(f"mfcc_{index}_std" for index in range(1, 14)),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    source_meta = json.loads(METADATA_SOURCE.read_text(encoding="utf-8"))
    contract = source_meta.get("feature_contract", {})
    if contract.get("n_features") != 26 or contract.get("std_ddof") != 0:
        raise ValueError("Decision Tree metadata does not match the 26-feature mean/std contract")
    description = str(contract.get("description", "")).lower()
    if "13 mfcc means" not in description or "13 mfcc standard deviations" not in description:
        raise ValueError("Decision Tree metadata does not declare 13 MFCC means and 13 standard deviations")

    # This is a local project artifact, supplied for conversion. sklearn warns
    # about the serialized version mismatch; parity below checks conversion.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        estimator = joblib.load(MODEL_SOURCE)
    if not isinstance(estimator, DecisionTreeClassifier):
        raise TypeError(f"Expected DecisionTreeClassifier, got {type(estimator).__name__}")
    if int(estimator.n_features_in_) != 26 or list(estimator.classes_) != [0, 1]:
        raise ValueError("Serialized Decision Tree must accept 26 features and classes [0, 1]")

    import onnx
    import onnxruntime as ort
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    model = convert_sklearn(
        estimator,
        initial_types=[("mfcc_vector", FloatTensorType([None, 26]))],
        options={id(estimator): {"zipmap": False}},
        target_opset=17,
    )
    onnx.checker.check_model(model)
    ONNX_PATH.write_bytes(model.SerializeToString())

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()
    if len(input_meta) != 1 or input_meta[0].name != "mfcc_vector" or input_meta[0].shape != [None, 26]:
        raise ValueError("Exported ONNX input does not match mfcc_vector [None, 26]")
    rng = np.random.default_rng(20261129)
    probe = rng.normal(size=(512, 26)).astype(np.float32)
    outputs = session.run(None, {input_meta[0].name: probe})
    names = [output.name for output in session.get_outputs()]
    probability_index = next(
        (index for index, name in enumerate(names) if "prob" in name.lower()),
        next((i for i, value in enumerate(outputs) if np.asarray(value).ndim == 2), -1),
    )
    if probability_index < 0:
        raise ValueError(f"ONNX export has no probability matrix: {names}")
    onnx_probabilities = np.asarray(outputs[probability_index], dtype=np.float64)
    sklearn_probabilities = estimator.predict_proba(probe).astype(np.float64)
    if onnx_probabilities.shape != sklearn_probabilities.shape:
        raise ValueError("ONNX and sklearn probability shapes differ")
    max_probability_error = float(np.max(np.abs(onnx_probabilities - sklearn_probabilities)))
    if max_probability_error > 1e-5:
        raise ValueError(f"ONNX probability parity failed: max abs error {max_probability_error}")
    parity = float(np.mean(np.argmax(onnx_probabilities, axis=1) == estimator.predict(probe)))
    if parity != 1.0:
        raise ValueError(f"ONNX label parity failed: agreement {parity}")

    digest = sha256(ONNX_PATH)
    metadata = {
        "model_version": f"decision_tree_{digest[:12]}",
        "lifecycle": "candidate_unselected",
        "candidate_id": "supplied_decision_tree_26_exploratory",
        "algorithm": "decision_tree",
        "input_type": "mfcc_vector",
        "output_type": "probabilities",
        "n_features": 26,
        "feature_contract_version": "mfcc_mean_std_26_v1",
        "feature_names": FEATURE_NAMES,
        "class_names": ["normal", "pathological"],
        "threshold": 0.5,
        "onnx_sha256": digest,
        "hyperparameters": estimator.get_params(deep=False),
        "training": {
            "n_samples": source_meta.get("training", {}).get("n_samples"),
            "protocol_status": source_meta.get("protocol_status", "exploratory"),
            "preprocessing_provenance": "Source metadata confirms 13 MFCC means + 13 standard deviations (ddof=0); it does not record the full training-time audio preprocessing parameters.",
            "source_joblib_sha256": sha256(MODEL_SOURCE),
            "source_metadata_sha256": sha256(METADATA_SOURCE),
        },
        "export_validation": {
            "probe_rows": int(len(probe)),
            "label_agreement": parity,
            "max_probability_absolute_error": max_probability_error,
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({
        "onnx_path": str(ONNX_PATH),
        "metadata_path": str(METADATA_PATH),
        "onnx_sha256": digest,
        "probe_rows": len(probe),
        "label_agreement": parity,
        "max_probability_absolute_error": max_probability_error,
        "protocol_status": metadata["training"]["protocol_status"],
    }, indent=2))


if __name__ == "__main__":
    main()
