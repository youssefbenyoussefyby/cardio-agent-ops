"""Export the final scratch ResNet18 checkpoint and verify ONNX parity.

The training source code was not included with the checkpoint. The reconstructed
half-width ResNet18 is accepted only when strict state loading and its documented
parameter count both match; this still cannot prove the original stride/pool code.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "resnet18_scratch_final.pt"
MODEL_INFO = HERE / "resnet18_final_model_info.json"
ONNX_PATH = HERE / "resnet18_scratch_final.onnx"
REPORT_PATH = HERE / "resnet18_onnx_parity.csv"
METADATA_PATH = HERE / "resnet18_scratch_final.json"


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if stride != 1 or in_channels != out_channels
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNet18Scratch(nn.Module):
    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.layer1 = nn.Sequential(BasicBlock(32, 32), BasicBlock(32, 32))
        self.layer2 = nn.Sequential(BasicBlock(32, 64, stride=2), BasicBlock(64, 64))
        self.layer3 = nn.Sequential(BasicBlock(64, 128, stride=2), BasicBlock(128, 128))
        self.layer4 = nn.Sequential(BasicBlock(128, 256, stride=2), BasicBlock(256, 256))
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.fc(self.pool(x).flatten(1))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if not WEIGHTS.is_file() or not MODEL_INFO.is_file():
        raise FileNotFoundError(f"Expected final checkpoint and model info in {HERE}")
    info = json.loads(MODEL_INFO.read_text(encoding="utf-8"))
    if info.get("model") != "ResNet18 Scratch" or info.get("input_shape") != [1, 64, 64]:
        raise ValueError("Provided ResNet model info does not match the expected final scratch model")

    model = ResNet18Scratch(num_classes=int(info.get("num_classes", 2)))
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    expected_count = int(info.get("trainable_parameters", -1))
    if parameter_count != expected_count:
        raise ValueError(f"Reconstructed parameter count {parameter_count} != metadata {expected_count}")
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(f"Strict state_dict load failed; architecture was not altered: {exc}") from exc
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

    graph = onnx.load(str(ONNX_PATH))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    onnx_output = session.run(["logits"], {"input": test_input})[0]
    max_error = float(np.max(np.abs(torch_output - onnx_output)))
    mean_error = float(np.mean(np.abs(torch_output - onnx_output)))
    status = "PASS" if max_error < 1e-4 and torch_output.shape == (4, 2) and onnx_output.shape == (4, 2) else "FAIL"
    with REPORT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "input_shape", "output_shape", "max_abs_error", "mean_abs_error", "status"])
        writer.writeheader()
        writer.writerow({
            "model": "resnet18_scratch_final",
            "input_shape": str(tuple(test_input.shape)),
            "output_shape": str(tuple(onnx_output.shape)),
            "max_abs_error": max_error,
            "mean_abs_error": mean_error,
            "status": status,
        })
    metadata = {
        "model_name": "resnet18_scratch_final",
        "model_family": "ResNet18 Scratch",
        "input_type": "mfcc_resized_image",
        "input_shape": [None, 1, 64, 64],
        "output_type": "logits",
        "num_classes": int(info["num_classes"]),
        "onnx_sha256": sha256(ONNX_PATH),
        "source_weights_sha256": sha256(WEIGHTS),
        "source_model_info_sha256": sha256(MODEL_INFO),
        "training_preprocessing": info.get("preprocessing"),
        "architecture_reconstruction": "Half-width ResNet18 inferred from state-dict keys and exact trainable parameter count; original training source code was not included, so stride/pooling implementation is not independently confirmed.",
        "parameter_count": parameter_count,
        "training_source": info.get("training_source"),
        "training_samples": info.get("final_training_samples"),
        "official_selection_status": "not determined by ONNX export",
        "parity_report": REPORT_PATH.name,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Weights: {WEIGHTS}")
    print("Strict state_dict load: PASS")
    print(f"Reconstructed parameters: {parameter_count}")
    print(f"ONNX: {ONNX_PATH}")
    print(f"PyTorch input/output: {tuple(test_input.shape)} / {tuple(torch_output.shape)}")
    print(f"ONNX input/output: {session.get_inputs()[0].shape} / {onnx_output.shape}")
    print(f"ONNX checker: PASS; max_abs_error={max_error:.9g}; mean_abs_error={mean_error:.9g}; parity={status}")
    if status != "PASS":
        raise RuntimeError(f"ResNet ONNX parity failed; report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
