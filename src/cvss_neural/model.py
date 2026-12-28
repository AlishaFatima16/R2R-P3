"""The neural network: one shared hidden layer, eight output heads.

TF-IDF vector (sparse text features, fitted on training text only)
  -> Linear(n_features, hidden) -> ReLU -> Dropout        (shared representation)
  -> one Linear(hidden, n_classes) head per CVSS metric   (8 softmax outputs)

Why this shape: the eight metrics are related (e.g. scope and the C/I/A impacts), so a shared
layer can learn features that help several metrics at once (multi-task learning). It sees exactly
the same input as the TF-IDF + logistic regression baseline, so any difference comes from the
shared layer and joint training, not from better features.
"""

from __future__ import annotations

import torch
from torch import nn


class MultiHeadMLP(nn.Module):
    def __init__(self, n_features: int, hidden: int, dropout: float, head_sizes: dict[str, int]):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.heads = nn.ModuleDict({m: nn.Linear(hidden, k) for m, k in head_sizes.items()})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.shared(x)
        return {m: head(z) for m, head in self.heads.items()}   # raw logits per metric
