"""TF-IDF text features and label encoding. Both are fitted on the TRAINING split only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from . import METRICS


def fit_vectorizer(train_text: pd.Series, max_features: int, ngram_max: int, min_df: int):
    vec = TfidfVectorizer(ngram_range=(1, ngram_max), min_df=min_df, max_features=max_features,
                          sublinear_tf=True, strip_accents="unicode", dtype=np.float32)
    vec.fit(train_text)
    return vec


def to_dense(x: sparse.spmatrix) -> torch.Tensor:
    return torch.from_numpy(np.asarray(x.todense(), dtype=np.float32))


def classes_from_spec(spec: dict) -> dict[str, list[str]]:
    """Fixed, sorted class order per metric (from label_spec.json)."""
    return {m: sorted(spec[m]["classes"]) for m in METRICS}


def encode_labels(df: pd.DataFrame, classes: dict[str, list[str]]) -> dict[str, np.ndarray]:
    out = {}
    for m in METRICS:
        index = {c: i for i, c in enumerate(classes[m])}
        out[m] = df[m].map(index).to_numpy()
        if np.isnan(out[m].astype(float)).any():
            raise ValueError(f"{m}: labels outside the label spec")
        out[m] = out[m].astype(np.int64)
    return out
