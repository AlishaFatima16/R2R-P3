"""Evaluation of the model and of a majority-class baseline, computed independently.

Per metric: accuracy, macro-F1 (primary: every class counts equally, so rare classes matter),
balanced accuracy, per-class precision/recall/F1/support and the confusion matrix.
Overall: mean macro-F1 over the eight metrics and exact-vector match (all eight right, on the
merged label space).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from . import METRICS


def metric_report(y_true, y_pred, classes: list[str]) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                          "support": int(s[i])} for i, c in enumerate(classes)},
        "confusion_matrix": {"labels": classes,
                             "matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist()},
    }


def summarise(truth: pd.DataFrame, pred: pd.DataFrame, classes: dict[str, list[str]]) -> dict:
    """truth/pred: DataFrames with one column per metric holding class labels."""
    per = {m: metric_report(truth[m].to_numpy(), pred[m].to_numpy(), classes[m]) for m in METRICS}
    exact = (truth[list(METRICS)].to_numpy() == pred[list(METRICS)].to_numpy()).all(axis=1)
    return {"n": int(len(truth)),
            "mean_macro_f1": float(np.mean([per[m]["macro_f1"] for m in METRICS])),
            "mean_accuracy": float(np.mean([per[m]["accuracy"] for m in METRICS])),
            "exact_vector_match": float(exact.mean()), "per_metric": per}


def majority_predictions(train: pd.DataFrame, n: int) -> pd.DataFrame:
    """Predict each metric's most frequent TRAINING class for every row (ties: first in sort)."""
    return pd.DataFrame({m: [train[m].value_counts().sort_index().idxmax()] * n for m in METRICS})


def probs_to_frame(probs: dict[str, np.ndarray], classes: dict[str, list[str]]) -> pd.DataFrame:
    cols = {}
    for m in METRICS:
        cols[f"{m}_pred"] = np.array(classes[m])[probs[m].argmax(1)]
        for i, c in enumerate(classes[m]):
            cols[f"{m}_prob_{c}"] = probs[m][:, i]
    return pd.DataFrame(cols)
