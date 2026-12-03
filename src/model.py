"""Dual-View 1D Convolutional Neural Network for exoplanet transit classification."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


class DualViewExoplanetCNN(nn.Module):
    """Astronet-inspired Dual-View 1D CNN processing Global (201) and Local (61) phase views."""

    def __init__(self, global_len: int = 201, local_len: int = 61, dropout: float = 0.3) -> None:
        super().__init__()
        self.global_len = global_len
        self.local_len = local_len

        # Global view branch: captures full-orbit phase context & secondary eclipses
        self.global_branch = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
        )

        # Local view branch: resolves transit ingress/egress U-shape vs V-shape
        self.local_branch = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
        )

        fused_dim = 64 * 8 + 64 * 4  # 768
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.67),
            nn.Linear(64, 1),
        )

    def forward_logits(
        self,
        global_view: torch.Tensor,
        local_view: torch.Tensor,
    ) -> torch.Tensor:
        """Compute raw classification logits from (B, 1, 201) and (B, 1, 61) tensors."""
        if global_view.dim() == 2:
            global_view = global_view.unsqueeze(1)
        if local_view.dim() == 2:
            local_view = local_view.unsqueeze(1)

        g_feat = self.global_branch(global_view)
        l_feat = self.local_branch(local_view)
        fused = torch.cat([g_feat, l_feat], dim=1)
        return self.classifier(fused).squeeze(-1)

    def forward(
        self,
        global_view: torch.Tensor,
        local_view: torch.Tensor,
    ) -> torch.Tensor:
        """Return exoplanet probability in [0, 1] via sigmoid activation."""
        return torch.sigmoid(self.forward_logits(global_view, local_view))


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Select CUDA if available and requested, otherwise CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_trained_model(
    weights_path: str | Path,
    device: torch.device | None = None,
) -> Tuple[DualViewExoplanetCNN, torch.device]:
    """Instantiate DualViewExoplanetCNN and load saved weights for offline inference."""
    dev = device or get_device(prefer_cuda=False)
    model = DualViewExoplanetCNN()
    state = torch.load(Path(weights_path), map_location=dev, weights_only=True)
    model.load_state_dict(state)
    model.to(dev)
    model.eval()
    return model, dev


@torch.no_grad()
def predict_exoplanet_probability(
    model: DualViewExoplanetCNN,
    global_view: np.ndarray,
    local_view: np.ndarray,
    device: torch.device | None = None,
) -> float:
    """Run single-sample inference and return exoplanet probability in [0, 1]."""
    dev = device or next(model.parameters()).device
    g_tensor = torch.as_tensor(global_view, dtype=torch.float32, device=dev).view(1, 1, -1)
    l_tensor = torch.as_tensor(local_view, dtype=torch.float32, device=dev).view(1, 1, -1)
    model.eval()
    prob = model(g_tensor, l_tensor).item()
    return float(prob)
