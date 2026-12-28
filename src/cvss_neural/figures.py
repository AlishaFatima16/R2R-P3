"""Static report figures (PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import METRICS  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def _style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2)


def training_curves(history: list[dict], best_epoch: int, path: Path):
    ep = [h["epoch"] for h in history]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150)
    a.plot(ep, [h["train_loss"] for h in history], color=SERIES[0], lw=2, label="train loss")
    a.plot(ep, [h["val_loss"] for h in history], color=SERIES[1], lw=2, label="validation loss")
    _style(a, "Loss (sum over 8 heads)", "Epoch", "Weighted cross-entropy")
    a.legend(frameon=False, fontsize=8)
    b.plot(ep, [h["val_macro_f1_mean"] for h in history], color=SERIES[0], lw=2)
    b.axvline(best_epoch, color=INK2, ls="--", lw=1)
    b.text(best_epoch, b.get_ylim()[0], f" best epoch {best_epoch}", color=INK2, fontsize=8, va="bottom")
    _style(b, "Validation macro-F1 (mean of 8 metrics)", "Epoch", "Macro-F1")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def confusion_grid(per_metric: dict, path: Path, title: str):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6), dpi=150)
    for ax, m in zip(axes.ravel(), METRICS):
        cm = np.array(per_metric[m]["confusion_matrix"]["matrix"], dtype=float)
        labels = per_metric[m]["confusion_matrix"]["labels"]
        rows = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(rows, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if rows[i, j] > 0.6 else INK)
        ax.set_xticks(range(len(labels)), labels, fontsize=8)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.set_title(f"{m}  (macro-F1 {per_metric[m]['macro_f1']:.2f})", fontsize=10, color=INK)
        ax.set_xlabel("predicted", fontsize=8, color=INK2)
        ax.set_ylabel("true", fontsize=8, color=INK2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
