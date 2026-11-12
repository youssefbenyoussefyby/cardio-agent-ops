"""ONNX Runtime inference for the exported cardio_model.onnx."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.preprocessor import TARGET_SR, WINDOW_SECONDS, prepare_signal

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", MODEL_DIR / "cardio_model.onnx"))
META_PATH = Path(os.getenv("MODEL_META_PATH", MODEL_DIR / "cardio_model.json"))

logger = logging.getLogger("audio-engine")

# Set MODEL_SHA256_ENFORCE=1 to refuse to start when the served ONNX does not
# match the hash recorded in its metadata. Default is warn, so a hand-edited
# model still starts but the mismatch is visible in the logs and `/model`.
SHA256_ENFORCE = os.getenv("MODEL_SHA256_ENFORCE", "0").strip().lower() in {"1", "true", "yes"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class AudioEngine:
    def __init__(self, model_path: Path | None = None, meta_path: Path | None = None) -> None:
        self.model_path = Path(model_path or MODEL_PATH)
        self.meta_path = Path(meta_path or META_PATH)
        self.session = None
        self.meta: dict[str, Any] = {
            "algorithm": "untrained",
            "input_type": "mfcc_vector",
            "class_names": ["normal", "pathological"],
        }
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            return
        if not self.meta_path.exists():
            raise RuntimeError(
                f"Model metadata is required beside the ONNX file: {self.meta_path}"
            )
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        if self.meta.get("input_type") not in {"mfcc_vector", "mel_image"}:
            raise ValueError("Model metadata input_type must be 'mfcc_vector' or 'mel_image'")
        if len(self.meta.get("class_names", [])) != 2:
            raise ValueError("Model metadata must define exactly two class_names in output-index order")

        served_sha = file_sha256(self.model_path)
        self.meta["served_onnx_sha256"] = served_sha
        declared_sha = str(self.meta.get("onnx_sha256") or "").strip().lower()
        if declared_sha and declared_sha != served_sha:
            message = (
                f"Model provenance mismatch: {self.model_path.name} sha256={served_sha} "
                f"but {self.meta_path.name} declares onnx_sha256={declared_sha}. "
                "The served file is not the artefact the metadata describes."
            )
            if SHA256_ENFORCE:
                raise RuntimeError(message)
            logger.warning(message)
        else:
            logger.info("Loaded ONNX model sha256=%s (%s)", served_sha, self.meta.get("algorithm"))

        import onnxruntime as ort

        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )

    @property
    def loaded(self) -> bool:
        return self.session is not None

    def analyze_wav(self, payload: bytes) -> dict[str, Any]:
        started = time.perf_counter()
        prepared = prepare_signal(payload)
        class_names = self.meta.get("class_names", ["normal", "pathological"])
        if self.session is None:
            raise RuntimeError(
                f"ONNX model is not loaded at {self.model_path}; install cardio_model.onnx and matching metadata."
            )
        predicted, pathological_probability, confidence = self._infer(prepared)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "predicted_class": class_names[int(predicted)],
            "confidence": round(float(confidence), 4),
            "pathological_probability": round(float(pathological_probability), 4),
            "detected_features": prepared["detected_features"],
            "algorithm": self.meta.get("algorithm", "unknown"),
            "model_sha256": self.meta.get("served_onnx_sha256"),
            "threshold": self.meta.get("threshold"),
            "sampling_rate_hz": TARGET_SR,
            "window_seconds": WINDOW_SECONDS,
            "inference_ms": round(elapsed_ms, 2),
            "preprocessing": prepared["summary"],
        }

    def _infer(self, prepared: dict[str, Any]) -> tuple[int, float, float]:
        assert self.session is not None
        input_name = self.session.get_inputs()[0].name
        input_type = self.meta.get("input_type", "mfcc_vector")
        if input_type == "mel_image":
            tensor = prepared["mel_image"][None, None, :, :].astype(np.float32)
        else:
            vector = prepared["mfcc_vector"].astype(np.float32)
            expected = self.session.get_inputs()[0].shape
            if isinstance(expected[-1], int) and expected[-1] > 0:
                vector = np.pad(vector, (0, max(0, expected[-1] - len(vector))))[: expected[-1]]
            tensor = vector[None, :]
        outputs = self.session.run(None, {input_name: tensor})
        output_type = str(self.meta.get("output_type", "logits"))
        threshold = float(self.meta.get("threshold", 0.5))

        probs = self._probabilities(outputs, output_type)
        if probs is not None:
            pathological_probability = float(np.clip(probs[1] if len(probs) > 1 else probs[0], 0.0, 1.0))
            if output_type == "probs":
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

    def _probabilities(self, outputs: list[Any], output_type: str) -> np.ndarray | None:
        """Return the 2-class score row, whatever order ONNX Runtime emits.

        skl2onnx exports `[label, probabilities]` for classifiers, but the
        order is not guaranteed. Prefer the output named `probabilities`,
        otherwise the last float matrix in the output list.
        """
        names = [o.name for o in self.session.get_outputs()] if self.session else []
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

        if output_type == "logits":
            exp = np.exp(row - np.max(row))
            return exp / exp.sum()
        if output_type == "probs":
            row = np.clip(row, 0.0, 1.0)
            total = row.sum()
            return row / total if total else np.full_like(row, 1.0 / len(row))
        return row
