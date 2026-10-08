"""ONNX Runtime inference for the exported cardio_model.onnx."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.preprocessor import TARGET_SR, WINDOW_SECONDS, prepare_signal

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", MODEL_DIR / "cardio_model.onnx"))
META_PATH = Path(os.getenv("MODEL_META_PATH", MODEL_DIR / "cardio_model.json"))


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
        if self.meta_path.exists():
            self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        if not self.model_path.exists():
            return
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
            summary = prepared["summary"]
            pathological_probability = min(1.0, float(summary["zero_crossing_rate"]) * 4.0)
            predicted = 1 if pathological_probability >= 0.5 else 0
            confidence = max(pathological_probability, 1.0 - pathological_probability)
        else:
            predicted, pathological_probability, confidence = self._infer(prepared)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "predicted_class": class_names[int(predicted)],
            "confidence": round(float(confidence), 4),
            "pathological_probability": round(float(pathological_probability), 4),
            "detected_features": prepared["detected_features"],
            "algorithm": self.meta.get("algorithm", "unknown"),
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
        first = outputs[0]
        if first.ndim == 2 and first.shape[1] >= 2 and first.dtype != np.int64:
            logits = first[0]
            if logits.min() < 0 or logits.max() > 1:
                exp = np.exp(logits - np.max(logits))
                probs = exp / exp.sum()
            else:
                probs = logits
            predicted = int(np.argmax(probs))
            pathological_probability = float(probs[1] if len(probs) > 1 else probs[0])
        else:
            predicted = int(first[0])
            if len(outputs) > 1 and isinstance(outputs[1], np.ndarray) and outputs[1].ndim == 2:
                pathological_probability = float(outputs[1][0][min(1, outputs[1].shape[1] - 1)])
            else:
                pathological_probability = 1.0 if predicted == 1 else 0.0
        confidence = max(pathological_probability, 1.0 - pathological_probability)
        return predicted, pathological_probability, confidence
