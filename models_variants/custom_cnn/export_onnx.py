"""Export the supplied Custom CNN weights to ONNX and check numerical parity."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "custom_cnn_final.pt"
METADATA_SOURCE = HERE / "model_metadata.json"
ONNX_PATH = HERE / "custom_cnn_final.onnx"
REPORT_PATH = HERE / "custom_cnn_onnx_parity.csv"
METADATA_PATH = HERE / "custom_cnn_final.json"


class CustomCNN(nn.Module):
    """Architecture recorded with custom_cnn_final.pt."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Trained weights not found: {WEIGHTS}")
    source_metadata = json.loads(METADATA_SOURCE.read_text(encoding="utf-8"))
    if source_metadata.get("model_name") != "custom_cnn":
        raise ValueError("The source metadata does not identify custom_cnn")
    if source_metadata.get("architecture", {}).get("input") != "1x64x64":
        raise ValueError("Custom CNN metadata does not confirm 1x64x64 input")

    model = CustomCNN()
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(f"Strict state_dict load failed; architecture was not changed: {exc}") from exc
    model.eval()

    rng = np.random.default_rng(42)
    test_input = rng.normal(size=(4, 1, 64, 64)).astype(np.float32)
    with torch.no_grad():
        torch_output = model(torch.from_numpy(test_input)).cpu().numpy()
    torch.onnx.export(
        model,
        torch.from_numpy(test_input[:1]),
        str(ONNX_PATH),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    import onnx
    import onnxruntime as ort

    onnx_model = onnx.load(str(ONNX_PATH))
    onnx.checker.check_model(onnx_model)
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    onnx_output = session.run(["logits"], {"input": test_input})[0]
    max_error = float(np.max(np.abs(torch_output - onnx_output)))
    mean_error = float(np.mean(np.abs(torch_output - onnx_output)))
    status = "PASS" if max_error < 1e-4 and torch_output.shape == (4, 2) and onnx_output.shape == (4, 2) else "FAIL"
    with REPORT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "input_shape", "output_shape", "max_abs_error", "mean_abs_error", "status"])
        writer.writeheader()
        writer.writerow({
            "model": "custom_cnn_final",
            "input_shape": str(tuple(test_input.shape)),
            "output_shape": str(tuple(onnx_output.shape)),
            "max_abs_error": max_error,
            "mean_abs_error": mean_error,
            "status": status,
        })
    metadata = {
        "model_name": "custom_cnn_final",
        "model_family": "Custom CNN",
        "input_type": "mel_image",
        "input_shape": [None, 1, 64, 64],
        "output_type": "logits",
        "class_names": ["normal", "pathological"],
        "n_features": None,
        "onnx_sha256": sha256(ONNX_PATH),
        "source_weights_sha256": sha256(WEIGHTS),
        "source_metadata_sha256": sha256(METADATA_SOURCE),
        "source_architecture": source_metadata["architecture"],
        "training_protocol_status": source_metadata.get("phase_6_status", "exploratory"),
        "training_preprocessing_provenance": "Input image contract is 1x64x64; exact WAV-to-Mel generation settings are not recorded in this metadata.",
        "parity_report": REPORT_PATH.name,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Weights: {WEIGHTS}")
    print(f"ONNX: {ONNX_PATH}")
    print(f"PyTorch input/output: {tuple(test_input.shape)} / {tuple(torch_output.shape)}")
    print(f"ONNX input/output: {session.get_inputs()[0].shape} / {onnx_output.shape}")
    print(f"ONNX checker: PASS; max_abs_error={max_error:.9g}; mean_abs_error={mean_error:.9g}; parity={status}")
    if status != "PASS":
        raise RuntimeError(f"Custom CNN ONNX parity failed; report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
