"""Choose the logistic regression settings on the validation split. Never loads the test split."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from cvss_neural import METRICS
from cvss_neural.dataset import load_dataset

from .models import fit_classifier, fit_vectorizer


def select(table: pd.DataFrame) -> dict:
    """Best C for each metric, then the vocabulary size with the best mean over the metrics.

    Ties go to the smaller C (stronger regularisation) and to the smaller vocabulary.
    """
    best = (
        table.sort_values(["val_macro_f1", "C"], ascending=[False, True], kind="stable")
        .groupby(["max_features", "metric"])
        .first()
    )
    means = best["val_macro_f1"].groupby("max_features").mean()  # index is sorted
    size = means.idxmax()  # first maximum
    chosen = best.loc[size]
    return {
        "max_features": int(size),
        "C": {m: float(chosen.loc[m, "C"]) for m in METRICS},
        "val_mean_macro_f1": float(means[size]),
        "val_macro_f1": {m: float(chosen.loc[m, "val_macro_f1"]) for m in METRICS},
    }


def run(cfg: dict, data_dir: Path) -> tuple[dict, pd.DataFrame]:
    """Try every setting. Returns the selected parameters and the full table of scores."""
    df, spec, manifest = load_dataset(("train", "val"), data_dir)
    train, val = (df[df["split"] == s] for s in ("train", "val"))
    rows = []
    for size in cfg["search"]["max_features"]:
        vectorizer = fit_vectorizer(cfg, size, train["text"])
        x_train = vectorizer.transform(train["text"])
        x_val = vectorizer.transform(val["text"])
        for c in cfg["search"]["C"]:
            for m in METRICS:
                pred = fit_classifier(cfg, c, x_train, train[m]).predict(x_val)
                score = f1_score(
                    val[m], pred, labels=sorted(spec[m]["classes"]), average="macro",
                    zero_division=0,
                )
                rows.append((size, c, m, float(score)))
    table = pd.DataFrame(rows, columns=["max_features", "C", "metric", "val_macro_f1"])
    return {"dataset_sha256": manifest["dataset_sha256"], **select(table)}, table
