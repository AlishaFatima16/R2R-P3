"""Mini-batches for training: a PyTorch Dataset and its DataLoader.

One batch of the final model (batch_size 64, hidden 128). max_features is 50,000, but only 30,639
terms appear in at least 3 training advisories, so that is the input size:
  x              (64, 30639)        float32 TF-IDF values
  shared layer   (64, 128)          after Linear -> ReLU -> Dropout
  each head      (64, 2 or 3)       raw logits for one CVSS metric
  y[metric]      (64,)              int64 class numbers, as CrossEntropyLoss expects
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import sparse
from torch.utils.data import DataLoader, Dataset

from . import METRICS
from .features import to_dense


class AdvisoryDataset(Dataset):
    """One item is one advisory: its TF-IDF row and its eight labels.

    The matrix stays sparse and a row is made dense only when it is asked for, because the
    whole training matrix would need about 530 MB of memory as dense numbers.
    """

    def __init__(self, X: sparse.spmatrix, y: dict[str, np.ndarray]):
        self.X = X
        self.y = {m: torch.from_numpy(y[m]) for m in METRICS}

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return to_dense(self.X[[i]])[0], {m: self.y[m][i] for m in METRICS}


def make_loader(data: AdvisoryDataset, batch_size: int, order: np.ndarray) -> DataLoader:
    """Batches in the given shuffled order; fit() draws a new order for every epoch.

    A DataLoader takes one number from PyTorch's global random stream each time it starts.
    Its own generator keeps that stream for dropout only, so the seed gives the same model.
    """
    return DataLoader(data, batch_size=batch_size, sampler=order.tolist(),
                      generator=torch.Generator())
