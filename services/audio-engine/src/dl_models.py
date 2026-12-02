"""Deep PCG classifiers on 2 s log-mel windows (contract ``mel_64x126_2k_v2``).

Three architectures from the project brief, all taking ``(n, 1, 64, 126)`` and
returning 2-class logits ``(n, 2)``:

* ``custom_cnn``: three Conv-BN-ReLU-MaxPool blocks, global average pool, dropout.
* ``resnet18``: torchvision ResNet18 with ImageNet weights (transfer learning);
  the RGB stem is averaged to one channel and the head replaced by 2 outputs.
* ``transformer_cnn``: a CNN front-end turns the spectrogram into one token per
  time step; a 2-layer Transformer encoder models the S1/S2 rhythm across the
  window; a CLS token is classified.

PyTorch is only needed for training and export (``requirements-train.txt``);
the audio engine serves the exported ONNX files with ONNX Runtime.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.preprocessor import MEL_WINDOW_SHAPE

MODEL_NAMES = ("custom_cnn", "resnet18", "transformer_cnn")
ONNX_INPUT = "mel_window"
ONNX_OUTPUT = "logits"

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - optional extra
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:

    def _conv_block(c_in: int, c_out: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    class CustomCNN(nn.Module):
        def __init__(self, dropout: float = 0.3) -> None:
            super().__init__()
            self.features = nn.Sequential(_conv_block(1, 16), _conv_block(16, 32), _conv_block(32, 64))
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(64, 2))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.pool(self.features(x)))

    def resnet18_transfer(pretrained: bool = True) -> nn.Module:
        """ImageNet ResNet18 adapted to 1-channel spectrograms and 2 classes."""
        import torchvision

        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = torchvision.models.resnet18(weights=weights)
        rgb = model.conv1.weight.data
        model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        model.conv1.weight.data = rgb.mean(dim=1, keepdim=True)
        model.fc = nn.Linear(model.fc.in_features, 2)
        return model

    class TransformerCNN(nn.Module):
        MAX_TOKENS = 256

        def __init__(self, d_model: int = 128, nhead: int = 4, layers: int = 2, dropout: float = 0.1) -> None:
            super().__init__()
            # (1, 64, T) -> (32, 16, T/4): pool frequency and time twice. Kept
            # narrow (16/32 channels) so a CPU epoch stays near a minute.
            self.cnn = nn.Sequential(_conv_block(1, 16), _conv_block(16, 32))
            freq_bins = MEL_WINDOW_SHAPE[1] // 4
            self.project = nn.Linear(32 * freq_bins, d_model)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.MAX_TOKENS, d_model))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            layer = nn.TransformerEncoderLayer(
                d_model, nhead, dim_feedforward=2 * d_model, dropout=dropout, batch_first=True
            )
            # Nested tensors are an inference fast path that does not trace to ONNX.
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feats = self.cnn(x)                                   # (B, C, F, T)
            b, c, f, t = feats.shape
            tokens = feats.permute(0, 3, 1, 2).reshape(b, t, c * f)  # one token per time step
            tokens = self.project(tokens)
            tokens = torch.cat([self.cls_token.expand(b, -1, -1), tokens], dim=1)
            tokens = tokens + self.pos_embed[:, : t + 1]
            encoded = self.encoder(tokens)
            return self.head(self.norm(encoded[:, 0]))

    def build_model(name: str, pretrained: bool = True) -> nn.Module:
        if name == "custom_cnn":
            return CustomCNN()
        if name == "resnet18":
            return resnet18_transfer(pretrained=pretrained)
        if name == "transformer_cnn":
            return TransformerCNN()
        raise ValueError(f"unknown deep model {name!r}; expected one of {MODEL_NAMES}")

    def export_onnx(model: nn.Module, path: Path, probe: np.ndarray) -> dict[str, Any]:
        """Export to ONNX (opset 17, dynamic batch) and check parity with PyTorch on ``probe``."""
        import onnx
        import onnxruntime as ort

        model = model.eval().cpu()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        dummy = torch.zeros((2, *MEL_WINDOW_SHAPE), dtype=torch.float32)
        export_kwargs: dict[str, Any] = {
            "opset_version": 17,
            "input_names": [ONNX_INPUT],
            "output_names": [ONNX_OUTPUT],
            "dynamic_axes": {ONNX_INPUT: {0: "n"}, ONNX_OUTPUT: {0: "n"}},
        }
        try:
            torch.onnx.export(model, (dummy,), str(path), dynamo=False, **export_kwargs)
        except TypeError:  # torch < 2.5 has no ``dynamo`` argument
            torch.onnx.export(model, (dummy,), str(path), **export_kwargs)
        onnx.checker.check_model(onnx.load(str(path)))

        probe = np.asarray(probe, dtype=np.float32)
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        onnx_logits = session.run(None, {ONNX_INPUT: probe})[0]
        with torch.no_grad():
            torch_logits = model(torch.from_numpy(probe)).numpy()
        max_err = float(np.max(np.abs(onnx_logits - torch_logits)))
        if max_err > 1e-3:
            raise RuntimeError(f"ONNX parity failed: max |logit difference| = {max_err}")
        return {"input_name": ONNX_INPUT, "input_shape": [None, *MEL_WINDOW_SHAPE],
                "output_name": ONNX_OUTPUT, "opset": 17, "parity_windows": int(len(probe)),
                "max_logit_error": max_err}
