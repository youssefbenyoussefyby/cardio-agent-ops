"""Strictly export the supplied Transformer-CNN weights using the architecture
specified in the accompanying user task. Never retrains or adjusts the model.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "transformer_cnn_final.pt"
ONNX_PATH = HERE / "transformer_cnn_final.onnx"
REPORT_PATH = HERE / "transformer_cnn_onnx_parity.csv"


class TransformerCNN(nn.Module):
    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.patch_embed = nn.Conv2d(64, 128, kernel_size=4, stride=4)
        layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=4,
            dim_feedforward=512,
            dropout=0.10,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 128))
        self.pos_embed = nn.Parameter(torch.zeros(1, 65, 128))
        self.classifier = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn(x)
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        if x.shape[1] != self.pos_embed.shape[1]:
            raise ValueError(
                "Specified architecture creates "
                f"{x.shape[1] - 1} image patches + CLS ({x.shape[1]} tokens), "
                f"but pos_embed requires {self.pos_embed.shape[1] - 1} patches "
                f"({self.pos_embed.shape[1]} tokens). No architecture changes were made."
            )
        x = self.encoder(x + self.pos_embed)
        return self.classifier(x[:, 0])


def main() -> None:
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Trained weights not found: {WEIGHTS}")
    model = TransformerCNN(num_classes=2)
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(f"Strict state_dict load failed; exact missing/unexpected keys follow: {exc}") from exc
    model.eval()

    print("Strict state_dict load: PASS; no missing or unexpected keys.")
    # Verify the specified 64x64 architecture before creating any ONNX file.
    rng = np.random.default_rng(42)
    test_input = rng.normal(size=(4, 1, 64, 64)).astype(np.float32)
    try:
        with torch.no_grad():
            model(torch.from_numpy(test_input))
    except ValueError as exc:
        message = str(exc)
        with REPORT_PATH.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["model", "input_shape", "output_shape", "max_abs_error", "mean_abs_error", "status"])
            writer.writeheader()
            writer.writerow({
                "model": "transformer_cnn_final",
                "input_shape": str(tuple(test_input.shape)),
                "output_shape": "unavailable (architecture forward failed)",
                "max_abs_error": "",
                "mean_abs_error": "",
                "status": "FAIL",
            })
        print(f"PyTorch input shape: {tuple(test_input.shape)}")
        print("PyTorch output shape: unavailable")
        print("ONNX input/output shape: not exported")
        print("ONNX checker: NOT RUN")
        print(f"Parity: FAIL — {message}")
        print(f"Report: {REPORT_PATH}")
        raise RuntimeError(message) from exc
    raise RuntimeError(
        "The specified architecture unexpectedly passed the positional-size check; "
        "review the architecture task before exporting rather than silently continuing."
    )


if __name__ == "__main__":
    main()
