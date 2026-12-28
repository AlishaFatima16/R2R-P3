"""Training loop with class-weighted loss and early stopping, and the evaluation routine.

Marking rules implemented here:
* evaluate() always switches the model to eval mode (dropout off) and runs under torch.no_grad()
  (no gradients are recorded), then restores the mode the model was in;
* the validation split is the only data used for early stopping; the test split never enters.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from scipy import sparse
from sklearn.metrics import f1_score
from torch import nn

from . import METRICS
from .batches import AdvisoryDataset, make_loader
from .features import to_dense
from .model import MultiHeadMLP


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_weights(y: np.ndarray, n_classes: int, cap: float = 10.0) -> torch.Tensor:
    """Inverse-frequency weights (n / (k * count)), capped so a tiny class cannot dominate."""
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = len(y) / (n_classes * np.maximum(counts, 1.0))
    return torch.tensor(np.minimum(w, cap), dtype=torch.float32)


def evaluate(model: nn.Module, X: sparse.spmatrix, batch_size: int = 256) -> dict[str, np.ndarray]:
    """Class probabilities per metric. Dropout off (eval mode) and no gradient tracking."""
    was_training = model.training
    model.eval()
    probs = {m: [] for m in METRICS}
    with torch.no_grad():
        for start in range(0, X.shape[0], batch_size):
            out = model(to_dense(X[start:start + batch_size]))
            for m in METRICS:
                probs[m].append(torch.softmax(out[m], dim=1).numpy())
    model.train(was_training)
    return {m: np.concatenate(p) for m, p in probs.items()}


def macro_f1_per_metric(probs: dict[str, np.ndarray], y: dict[str, np.ndarray],
                        classes: dict[str, list[str]]) -> dict[str, float]:
    return {m: float(f1_score(y[m], probs[m].argmax(1), labels=range(len(classes[m])),
                              average="macro", zero_division=0)) for m in METRICS}


@dataclass
class FitResult:
    model: MultiHeadMLP
    best_epoch: int
    best_val_macro_f1: float
    history: list[dict]


def fit(params: dict, X_tr, y_tr: dict, X_va, y_va: dict, classes: dict, train_cfg: dict,
        on_epoch: Callable[[int, dict], None] | None = None) -> FitResult:
    """Train on the training split, early-stop on mean validation macro-F1, return the best
    epoch's weights. `on_epoch(epoch, logs)` lets callers log to MLflow or prune Optuna trials."""
    set_seed(train_cfg["seed"])
    model = MultiHeadMLP(X_tr.shape[1], params["hidden"], params["dropout"],
                         {m: len(classes[m]) for m in METRICS})
    opt = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    losses = {m: nn.CrossEntropyLoss(weight=class_weights(y_tr[m], len(classes[m]))) for m in METRICS}
    data = AdvisoryDataset(X_tr, y_tr)
    rng = np.random.default_rng(train_cfg["seed"])
    bs, n = train_cfg["batch_size"], X_tr.shape[0]

    best = (-1.0, 0, None)
    history, waited = [], 0
    for epoch in range(1, train_cfg["max_epochs"] + 1):
        model.train()
        total = 0.0
        for xb, yb in make_loader(data, bs, rng.permutation(n)):
            out = model(xb)                                          # forward
            loss = sum(losses[m](out[m], yb[m]) for m in METRICS)    # one loss per head, added
            opt.zero_grad()      # clear old gradients: PyTorch adds new ones to them
            loss.backward()      # compute the gradient of the loss for every weight
            opt.step()           # move the weights a small step
            total += loss.item() * len(xb)

        val_probs = evaluate(model, X_va)
        # same weighted loss as training, computed from the eval-mode probabilities
        val_loss = float(sum(
            nn.functional.nll_loss(torch.log(torch.from_numpy(val_probs[m]).clamp_min(1e-12)),
                                   torch.from_numpy(y_va[m]), weight=losses[m].weight).item()
            for m in METRICS))
        f1 = macro_f1_per_metric(val_probs, y_va, classes)
        logs = {"train_loss": total / n, "val_loss": val_loss,
                "val_macro_f1_mean": float(np.mean(list(f1.values()))),
                **{f"val_macro_f1_{m}": v for m, v in f1.items()}}
        history.append({"epoch": epoch, **logs})
        if on_epoch is not None:
            on_epoch(epoch, logs)
        if logs["val_macro_f1_mean"] > best[0]:
            best = (logs["val_macro_f1_mean"], epoch,
                    {k: v.detach().clone() for k, v in model.state_dict().items()})
            waited = 0
        else:
            waited += 1
            if waited >= train_cfg["patience"]:
                break
    model.load_state_dict(best[2])
    model.eval()
    return FitResult(model, best[1], best[0], history)
