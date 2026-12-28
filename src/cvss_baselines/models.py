"""The two baselines. Both learn from the training split only and read no column but `text`."""

from __future__ import annotations

import warnings
from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from cvss_neural import METRICS


def _frame(test: pd.DataFrame, name: str, columns: Mapping) -> pd.DataFrame:
    """Team prediction format: group_id, split, model_name, then the prediction columns."""
    return pd.DataFrame(
        {
            "group_id": test["group_id"].to_numpy(),
            "split": test["split"].to_numpy(),
            "model_name": name,
            **columns,
        }
    )


def majority(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Always predict each metric's most common training label (ties: first alphabetically)."""
    # Series.mode() returns all tied values in sorted order.
    return _frame(test, "majority", {f"{m}_pred": train[m].mode().iloc[0] for m in METRICS})


def make_vectorizer(cfg: dict, max_features: int) -> TfidfVectorizer:
    """The neural track's text features, so that only the model differs between the two."""
    return TfidfVectorizer(
        ngram_range=(1, cfg["tfidf"]["ngram_max"]),
        min_df=cfg["tfidf"]["min_df"],
        max_features=max_features,
        sublinear_tf=True,
        strip_accents="unicode",
    )


def fit_classifier(cfg: dict, c: float, x, y: pd.Series) -> LogisticRegression:
    settings = cfg["logreg"]
    model = LogisticRegression(
        C=c, class_weight=settings["class_weight"], max_iter=settings["max_iter"]
    )
    # One thread keeps the arithmetic order, and so the result, the same on every run.
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        # scikit-learn 1.10 renames C to alpha = 1/C. C works in every version the project allows.
        warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)
        return model.fit(x, y)


class LogReg:
    """TF-IDF followed by one independent logistic regression per CVSS metric."""

    def __init__(self, cfg: dict, params: dict, classes: Mapping[str, list[str]]):
        self.cfg, self.params, self.classes = cfg, params, classes

    def fit(self, train: pd.DataFrame) -> LogReg:
        for m in METRICS:
            if set(train[m]) != set(self.classes[m]):
                raise ValueError(f"{m}: training labels differ from the label spec")
        self.vectorizer = make_vectorizer(self.cfg, self.params["max_features"])
        x = self.vectorizer.fit_transform(train["text"])
        self.classifiers = {
            m: fit_classifier(self.cfg, self.params["C"][m], x, train[m]) for m in METRICS
        }
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        x = self.vectorizer.transform(frame["text"])
        columns = {}
        for m in METRICS:
            model = self.classifiers[m]
            probability = model.predict_proba(x)
            columns[f"{m}_pred"] = model.classes_[probability.argmax(axis=1)].astype(object)
            for i, label in enumerate(model.classes_):
                columns[f"{m}_prob_{label}"] = np.asarray(probability[:, i])
        return _frame(frame, "logreg", columns)
