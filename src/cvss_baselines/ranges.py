"""Base-score ranges for predictions whose labels may be merged.

`label_spec.json` can merge rare classes: here AV=L+P means "Local or Physical". Such a
prediction fits several CVSS vectors, so it gets the lowest and highest score among them. An
exact score is given only if all eight predicted labels are unmerged.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import product

import numpy as np
import pandas as pd

from cvss_neural import METRICS

from .scoring import base_score


def _members(metric: str, label: str, spec: Mapping) -> list[str]:
    classes = spec[metric]["classes"]
    if label not in classes:
        raise ValueError(f"{metric}: {label!r} is not in the label spec {sorted(classes)}")
    return classes[label]


def score_range(vector: Mapping[str, str], spec: Mapping) -> tuple[float, float]:
    """Lowest and highest base score among all vectors that the labels can stand for."""
    options = [_members(m, vector[m], spec) for m in METRICS]
    scores = [base_score(dict(zip(METRICS, values, strict=True))) for values in product(*options)]
    return min(scores), max(scores)


def score_predictions(pred: pd.DataFrame, spec: Mapping) -> pd.DataFrame:
    """One row per prediction: score_min, score_max, and score_exact (empty if a label is merged)."""
    rows = []
    for record in pred.to_dict("records"):
        vector = {m: record[f"{m}_pred"] for m in METRICS}
        low, high = score_range(vector, spec)
        merged = any(len(_members(m, vector[m], spec)) > 1 for m in METRICS)
        rows.append((record["group_id"], low, high, np.nan if merged else low))
    return pd.DataFrame(rows, columns=["group_id", "score_min", "score_max", "score_exact"])


def true_scores(frame: pd.DataFrame) -> pd.Series:
    """Scores of the published vectors, from the original labels before any merging."""
    return pd.Series(
        [base_score({m: row[f"{m}_raw"] for m in METRICS}) for row in frame.to_dict("records")],
        index=frame.index,
        name="score_true",
        dtype=float,
    )


def summarise_scores(scores: pd.DataFrame, truth: pd.Series) -> dict:
    """Coverage and width over all rows, then separately for exact scores and merged ranges.

    Coverage is the share of advisories whose published score lies inside [score_min, score_max].
    An exact score is a range of width zero, so it only counts if it equals the published score.
    `scores` and `truth` must be in the same row order.
    """
    low, high = scores.score_min.to_numpy(float), scores.score_max.to_numpy(float)
    actual = truth.to_numpy(float)
    covered = (low <= actual) & (actual <= high)
    exact = scores.score_exact.notna().to_numpy()

    def mean(values: np.ndarray) -> float | None:
        return float(values.mean()) if len(values) else None

    return {
        "coverage": mean(covered),
        "mean_width": mean(high - low),
        "exact_scores": {
            "rows": int(exact.sum()),
            "share": mean(exact),
            "correct": mean(covered[exact]),
            "mean_absolute_error": mean(np.abs(low - actual)[exact]),
        },
        "merged_ranges": {
            "rows": int((~exact).sum()),
            "share": mean(~exact),
            "coverage": mean(covered[~exact]),
            "mean_width": mean((high - low)[~exact]),
        },
    }
