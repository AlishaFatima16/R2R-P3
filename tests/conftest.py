"""Tiny OSV snapshots and datasets built in temporary folders: no network, no real data."""

from __future__ import annotations

import copy
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from cvss_neural import METRICS
from cvss_neural.config import load_config

V_NET = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"
V_LOCAL = "CVSS:3.1/AV:L/AC:H/PR:L/UI:R/S:U/C:L/I:N/A:N"


def osv(rid, published="2020-01-01T00:00:00Z", aliases=(), vector=None, summary="text",
        details="", withdrawn=None):
    doc = {"id": rid, "published": published, "aliases": list(aliases), "summary": summary,
           "details": details}
    if vector:
        doc["severity"] = [{"type": "CVSS_V3", "score": vector}]
    if withdrawn:
        doc["withdrawn"] = withdrawn
    return doc


def write_zip(path, docs: dict):
    with zipfile.ZipFile(path, "w") as z:
        for name, doc in docs.items():
            z.writestr(name, doc if isinstance(doc, str) else json.dumps(doc))
    return path


@pytest.fixture
def cfg():
    c = copy.deepcopy(load_config())
    c["prepare"]["min_train_count"] = 2
    c["train"].update(max_epochs=3, patience=2, batch_size=16)
    c["tfidf"]["min_df"] = 1
    return c


def synthetic_dataset(n=120, seed=0):
    """Texts whose words determine the labels, so a model can learn them."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        net = i % 2 == 0
        vec = V_NET if net else V_LOCAL
        words = ("remote network request unauthenticated" if net else "local file user opens")
        rows.append({"group_id": f"G{i:04d}", "record_ids": f"G{i:04d}",
                     "published_at": pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(days=i),
                     "text": f"{words} issue {rng.integers(1000)}", "vector": vec})
    df = pd.DataFrame(rows)
    df["split"] = ["train"] * int(n * .7) + ["val"] * int(n * .15) + ["test"] * (n - int(n * .7) - int(n * .15))
    for m in METRICS:
        df[m] = df["vector"].str.extract(rf"/{m}:(\w)")[0]
    classes = {m: sorted(df[m].unique()) for m in METRICS}
    return df, classes
