"""ONNX Runtime inference for the PCG classifiers.

Two input contracts are served, each declared in the model's metadata:

* ``mfcc_vector`` (``mfcc_mean_std_26_2k_v2``): one 26-value vector per recording
  (Decision Tree, SVM);
* ``mel_windows`` (``mel_64x126_2k_v2``): 2 s log-mel windows; the recording
  probability is the mean of the window probabilities (CNN, ResNet18,
  Transformer-CNN).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.preprocessor import (
    FEATURE_CONTRACT_VERSION,
    FEATURE_NAMES,
    MEL_CONTRACT_VERSION,
    MEL_WINDOW_SHAPE,
    N_FEATURES,
    TARGET_SR,
    WINDOW_SECONDS,
    FeatureContractError,
    mel_windows,
    prepare_signal,
)

INPUT_CONTRACTS = {"mfcc_vector": FEATURE_CONTRACT_VERSION, "mel_windows": MEL_CONTRACT_VERSION}
# Variant folders hold cardio_model.* (any input type) or the older cardio_model_26.* name.
MODEL_FILE_STEMS = ("cardio_model", "cardio_model_26")

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", MODEL_DIR / "cardio_model_26.onnx"))
META_PATH = Path(os.getenv("MODEL_META_PATH", MODEL_DIR / "cardio_model_26.json"))
MODEL_VARIANTS_DIR = Path(os.getenv("MODEL_VARIANTS_DIR", MODEL_DIR / "variants"))
DEFAULT_MODEL_VARIANT = os.getenv("DEFAULT_MODEL_VARIANT", "svm_rbf")

logger = logging.getLogger("audio-engine")

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_version_digest(meta: dict[str, Any], preprocessing: dict[str, Any]) -> str:
    """Identify the full serving contract, including threshold and preprocessing."""
    identity = {
        "onnx_sha256": meta.get("served_onnx_sha256") or meta.get("onnx_sha256"),
        "algorithm": meta.get("algorithm"),
        "input_type": meta.get("input_type"),
        "output_type": meta.get("output_type"),
        "n_features": meta.get("n_features"),
        "class_names": meta.get("class_names"),
        "threshold": meta.get("threshold"),
        "preprocessing": preprocessing,
    }
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AudioEngine:
    def __init__(
        self,
        model_path: Path | None = None,
        meta_path: Path | None = None,
        *,
        load_variants: bool = True,
    ) -> None:
        self.model_path = Path(model_path or MODEL_PATH)
        self.meta_path = Path(meta_path or META_PATH)
        self.session = None
        self.models: dict[str, dict[str, Any]] = {}
        self.default_variant = DEFAULT_MODEL_VARIANT
        self.meta: dict[str, Any] = {
            "algorithm": "unavailable",
            "input_type": "mfcc_vector",
            "class_names": ["normal", "pathological"],
            "feature_contract_version": FEATURE_CONTRACT_VERSION,
            "n_features": N_FEATURES,
        }
        self._load()
        if self.session is not None:
            primary_variant = self._variant_name(self.meta)
            self.models[primary_variant] = {
                "session": self.session,
                "meta": self.meta,
                "model_path": self.model_path,
            }
        if load_variants:
            self._load_variants()
        if self.default_variant not in self.models and self.models:
            self.default_variant = next(iter(self.models))
        default_model = self.models.get(self.default_variant)
        if default_model:
            self.session = default_model["session"]
            self.meta = default_model["meta"]
            self.model_path = default_model["model_path"]

    @staticmethod
    def _variant_name(meta: dict[str, Any]) -> str:
        algorithm = str(meta.get("algorithm", "")).lower()
        return "decision_tree" if "tree" in algorithm else "svm_rbf" if "svm" in algorithm else algorithm

    def _load_variants(self) -> None:
        if not MODEL_VARIANTS_DIR.is_dir():
            return
        for variant_dir in sorted(path for path in MODEL_VARIANTS_DIR.iterdir() if path.is_dir()):
            variant = variant_dir.name
            stem = next((s for s in MODEL_FILE_STEMS if (variant_dir / f"{s}.onnx").is_file()),
                        MODEL_FILE_STEMS[-1])
            model_path = variant_dir / f"{stem}.onnx"
            meta_path = variant_dir / f"{stem}.json"
            if not model_path.is_file() or not meta_path.is_file():
                logger.warning("Skipping incomplete model variant %s", variant)
                continue
            if variant in self.models:
                continue
            try:
                candidate = AudioEngine(model_path, meta_path, load_variants=False)
                if candidate.session is None:
                    continue
                self.models[variant] = {
                    "session": candidate.session,
                    "meta": candidate.meta,
                    "model_path": model_path,
                }
            except Exception:
                logger.exception("Skipping invalid model variant %s", variant)

    def _load(self) -> None:
        if not self.model_path.exists():
            return
        if not self.meta_path.exists():
            raise RuntimeError(
                f"Model metadata is required beside the ONNX file: {self.meta_path}"
            )
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        input_type = self.meta.get("input_type")
        if input_type not in INPUT_CONTRACTS:
            raise FeatureContractError(
                f"Model input_type must be one of {sorted(INPUT_CONTRACTS)}, got {input_type!r}"
            )
        if self.meta.get("feature_contract_version") != INPUT_CONTRACTS[input_type]:
            raise FeatureContractError(
                f"The configured model is not marked for the {INPUT_CONTRACTS[input_type]} contract; "
                "legacy models must not be served by this Audio Engine."
            )
        if input_type == "mfcc_vector":
            if self.meta.get("n_features") != N_FEATURES:
                raise FeatureContractError(
                    f"Canonical model metadata must declare n_features={N_FEATURES}"
                )
            if self.meta.get("feature_names") != list(FEATURE_NAMES):
                raise FeatureContractError("Model metadata feature_names do not match the canonical order")
        if len(self.meta.get("class_names", [])) != 2:
            raise ValueError("Model metadata must define exactly two class_names in output-index order")

        served_sha = file_sha256(self.model_path)
        self.meta["served_onnx_sha256"] = served_sha
        declared_sha = str(self.meta.get("onnx_sha256") or "").strip().lower()
        if not declared_sha:
            raise RuntimeError("Canonical model metadata must declare onnx_sha256")
        if declared_sha != served_sha:
            message = (
                f"Model provenance mismatch: {self.model_path.name} sha256={served_sha} "
                f"but {self.meta_path.name} declares onnx_sha256={declared_sha}. "
                "The served file is not the artefact the metadata describes."
            )
            raise RuntimeError(message)
        else:
            logger.info("Loaded ONNX model sha256=%s (%s)", served_sha, self.meta.get("algorithm"))

        import onnxruntime as ort

        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )
        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise FeatureContractError(f"Canonical ONNX must have one input, got {len(inputs)}")
        model_input = inputs[0]
        if input_type == "mel_windows":
            if model_input.name != "mel_window" or list(model_input.shape[1:]) != list(MEL_WINDOW_SHAPE):
                raise FeatureContractError(
                    f"Window ONNX input must be mel_window [n, {', '.join(map(str, MEL_WINDOW_SHAPE))}], "
                    f"got {model_input.name} {model_input.shape}"
                )
        elif model_input.name != "mfcc_vector" or model_input.shape != [None, N_FEATURES]:
            raise FeatureContractError(
                f"Canonical ONNX input must be mfcc_vector [None, {N_FEATURES}], "
                f"got {model_input.name} {model_input.shape}"
            )
        if model_input.type != "tensor(float)":
            raise FeatureContractError(
                f"Canonical ONNX input must be float32, got {model_input.type}"
            )

    @property
    def loaded(self) -> bool:
        return self.session is not None

    def analyze_wav(self, payload: bytes, model_variant: str | None = None) -> dict[str, Any]:
        variant = model_variant or self.default_variant
        selected = self.models.get(variant)
        if selected is None:
            raise RuntimeError(
                f"Model variant '{variant}' is not loaded. Available variants: {', '.join(self.models)}"
            )
        started = time.perf_counter()
        prepared = prepare_signal(payload)
        meta = selected["meta"]
        class_names = meta.get("class_names", ["normal", "pathological"])
        if meta.get("input_type") == "mel_windows":
            predicted, pathological_probability, confidence = self._infer_windows(
                prepared, selected["session"], meta
            )
        else:
            predicted, pathological_probability, confidence = self._infer(
                prepared, selected["session"], meta
            )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "predicted_class": class_names[int(predicted)],
            "confidence": round(float(confidence), 4),
            "pathological_probability": round(float(pathological_probability), 4),
            "detected_features": prepared["detected_features"],
            "algorithm": meta.get("algorithm", "unknown"),
            "model_variant": variant,
            "model_sha256": meta.get("served_onnx_sha256"),
            "threshold": meta.get("threshold"),
            "sampling_rate_hz": TARGET_SR,
            "window_seconds": WINDOW_SECONDS,
            "inference_ms": round(elapsed_ms, 2),
            "preprocessing": prepared["summary"],
        }

    def _infer(
        self,
        prepared: dict[str, Any],
        session: Any | None = None,
        meta: dict[str, Any] | None = None,
    ) -> tuple[int, float, float]:
        session = session or self.session
        meta = meta or self.meta
        assert session is not None
        model_input = session.get_inputs()[0]
        vector = np.asarray(prepared.get("mfcc_vector"), dtype=np.float32)
        if vector.shape != (N_FEATURES,):
            raise FeatureContractError(
                f"Expected exactly {N_FEATURES} MFCC mean/std features, got shape {vector.shape}"
            )
        if model_input.shape != [None, N_FEATURES]:
            raise FeatureContractError(
                f"ONNX input dimension changed after load: {model_input.shape}"
            )
        if not np.isfinite(vector).all():
            raise FeatureContractError("MFCC feature vector contains NaN or infinite values")
        input_name = model_input.name
        tensor = vector[None, :]
        outputs = session.run(None, {input_name: tensor})
        output_type = str(meta.get("output_type", "logits"))
        threshold = float(meta.get("threshold", 0.5))

        probs = self._probabilities(outputs, output_type, session)
        if probs is not None:
            pathological_probability = float(np.clip(probs[1] if len(probs) > 1 else probs[0], 0.0, 1.0))
            if output_type.lower() in {"probs", "probabilities"}:
                # Deployed model: the operating point is the tuned threshold, not 0.5.
                predicted = int(pathological_probability >= threshold)
            else:
                predicted = int(np.argmax(probs))
        else:
            predicted = int(np.asarray(outputs[0]).reshape(-1)[0])
            if len(outputs) > 1 and isinstance(outputs[1], np.ndarray) and outputs[1].ndim == 2:
                pathological_probability = float(outputs[1][0][min(1, outputs[1].shape[1] - 1)])
            else:
                pathological_probability = 1.0 if predicted == 1 else 0.0

        confidence = (
            pathological_probability if predicted == 1 else 1.0 - pathological_probability
        )
        return predicted, pathological_probability, confidence

    @staticmethod
    def _infer_windows(
        prepared: dict[str, Any], session: Any, meta: dict[str, Any]
    ) -> tuple[int, float, float]:
        """Score every 2 s window; the recording probability is their mean."""
        windows = mel_windows(prepared["signal"])
        if not np.isfinite(windows).all():
            raise FeatureContractError("Mel windows contain NaN or infinite values")
        logits = np.asarray(session.run(None, {session.get_inputs()[0].name: windows})[0], dtype=np.float64)
        if logits.ndim != 2 or logits.shape != (len(windows), 2):
            raise FeatureContractError(f"Window model must return (n, 2) logits, got {logits.shape}")
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        p = float(np.clip((exp[:, 1] / exp.sum(axis=1)).mean(), 0.0, 1.0))
        predicted = int(p >= float(meta.get("threshold", 0.5)))
        return predicted, p, p if predicted == 1 else 1.0 - p

    def _probabilities(
        self, outputs: list[Any], output_type: str, session: Any | None = None
    ) -> np.ndarray | None:
        """Return the 2-class score row, whatever order ONNX Runtime emits.

        skl2onnx exports `[label, probabilities]` for classifiers, but the
        order is not guaranteed. Prefer the output named `probabilities`,
        otherwise the last float matrix in the output list.
        """
        session = session or self.session
        names = [o.name for o in session.get_outputs()] if session else []
        row: np.ndarray | None = None
        if "probabilities" in names:
            candidate = np.asarray(outputs[names.index("probabilities")], dtype=float)
            if candidate.ndim == 2 and candidate.shape[1] >= 2:
                row = candidate[0]
        if row is None:
            candidates = [
                np.asarray(out, dtype=float)
                for out in outputs
                if np.asarray(out).ndim == 2 and np.asarray(out).shape[1] >= 2
            ]
            if not candidates:
                return None
            row = candidates[-1][0]

        if output_type.lower() == "logits":
            exp = np.exp(row - np.max(row))
            return exp / exp.sum()
        if output_type.lower() in {"probs", "probabilities"}:
            row = np.clip(row, 0.0, 1.0)
            total = row.sum()
            return row / total if total else np.full_like(row, 1.0 / len(row))
        return row
