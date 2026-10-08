"""Deep models for the 5-algorithm audio benchmark (PyTorch, optional at runtime)."""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - optional extra
    TORCH_AVAILABLE = False
    torch = None  # type: ignore
    nn = None  # type: ignore


if TORCH_AVAILABLE:

    class CustomCNN(nn.Module):
        """Custom 2D CNN on Mel spectrograms."""

        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
            self.pool = nn.MaxPool2d(2)
            self.fc = nn.Linear(16 * 16 * 16, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.pool(F.relu(self.conv1(x)))
            x = self.pool(F.relu(self.conv2(x)))
            return self.fc(torch.flatten(x, 1))

    class ResidualBlock(nn.Module):
        def __init__(self, channels: int) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
            self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            residual = x
            x = F.relu(self.conv1(x))
            x = self.conv2(x)
            return F.relu(x + residual)

    class ResNetTransfer(nn.Module):
        """Compact residual CNN. Loads ResNet18 stem weights when torchvision is present."""

        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=7, stride=2, padding=3),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )
            self.layer = ResidualBlock(16)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(16, 2)
            self._try_load_resnet18_stem()

        def _try_load_resnet18_stem(self) -> None:
            """Transfer the ResNet18 first convolution into a 1-channel stem when torchvision is installed."""
            try:
                from torchvision.models import ResNet18_Weights, resnet18

                backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
                rgb = backbone.conv1.weight.detach().mean(dim=1, keepdim=True)
                conv = self.stem[0]
                adapted = rgb.repeat(max(1, conv.out_channels // rgb.shape[0] + 1), 1, 1, 1)
                with torch.no_grad():
                    conv.weight.copy_(adapted[: conv.out_channels, :, : conv.kernel_size[0], : conv.kernel_size[1]])
            except Exception:
                return

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.stem(x)
            x = self.layer(x)
            x = self.pool(x).flatten(1)
            return self.fc(x)

    class TransformerCNN(nn.Module):
        """CNN front-end + Transformer encoder (Conformer-style hybrid)."""

        def __init__(self, d_model: int = 32, nhead: int = 4) -> None:
            super().__init__()
            self.front = nn.Conv2d(1, d_model, kernel_size=3, stride=2, padding=1)
            self.pool = nn.AdaptiveAvgPool2d((8, 8))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=64,
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
            self.fc = nn.Linear(d_model, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = F.relu(self.front(x))
            x = self.pool(x)
            tokens = x.flatten(2).transpose(1, 2)
            encoded = self.encoder(tokens)
            return self.fc(encoded.mean(dim=1))

    MODEL_CTORS = {
        "custom_cnn": CustomCNN,
        "resnet_transfer": ResNetTransfer,
        "transformer_cnn": TransformerCNN,
    }
else:
    MODEL_CTORS = {}


def _pathological_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true == 1
    if not np.any(mask):
        return 0.0
    return float(np.mean(y_pred[mask] == 1))


def train_torch_classifier(
    name: str,
    images: np.ndarray,
    labels: np.ndarray,
    epochs: int = 4,
    lr: float = 1e-3,
) -> dict[str, Any]:
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for deep models. Install requirements-train.txt.")

    device = torch.device("cpu")
    model = MODEL_CTORS[name]().to(device)
    x = torch.tensor(images[:, None, :, :], dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    n = len(y)
    split = max(1, int(0.8 * n))
    train_ds = TensorDataset(x[:split], y[:split])
    val_x, val_y = x[split:], y[split:]
    loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    last_loss = 0.0
    for _ in range(epochs):
        for xb, yb in loader:
            optim.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optim.step()
            last_loss = float(loss.item())

    model.eval()
    with torch.no_grad():
        logits = model(val_x if len(val_y) else x)
        pred = logits.argmax(dim=1).cpu().numpy()
        truth = (val_y if len(val_y) else y).cpu().numpy()
        recall = _pathological_recall(truth, pred)

    return {
        "name": name,
        "model": model,
        "input_type": "mel_image",
        "recall_pathological": recall,
        "val_loss": last_loss,
        "framework": "pytorch",
    }


def export_torch_onnx(model: Any, path: str, height: int = 64, width: int = 64) -> None:
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required to export deep ONNX models.")
    dummy = torch.zeros(1, 1, height, width)
    model.eval()
    torch.onnx.export(
        model,
        dummy,
        path,
        input_names=["mel_image"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"mel_image": {0: "batch"}, "logits": {0: "batch"}},
    )
