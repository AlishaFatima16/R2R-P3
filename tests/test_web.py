"""The committed dashboard must carry the same model and results as the saved files."""

import base64
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from cvss_neural import METRICS

ROOT = Path(__file__).resolve().parents[1]


def payload() -> dict:
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    return json.loads(re.search(r"^const D = (.*);$", page, re.MULTILINE).group(1))


def test_page_model_reproduces_saved_test_predictions():
    model = payload()["model"]
    raw = {k: base64.b64decode(model[k]) for k in ("idf", "scale", "weights")}
    words = model["vocab"].split("\n")
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode",
                          vocabulary={w: i for i, w in enumerate(words)})
    vec.idf_ = np.frombuffer(raw["idf"], "<f4").astype(float)
    scale = np.frombuffer(raw["scale"], "<f4")
    first = np.frombuffer(raw["weights"], "i1").reshape(len(words), model["hidden"]) * scale[:, None]
    data = pd.read_parquet(ROOT / "data/processed/cvss_v1.parquet")
    saved = pd.read_parquet(ROOT / "artifacts/predictions_mlp_test.parquet")
    text = data.set_index("group_id").loc[saved.group_id, "text"]
    hidden = np.maximum(vec.transform(text) @ first + model["bias"], 0)
    for m in METRICS:
        head = model["heads"][m]
        best = (hidden @ np.array(head["w"]).T + head["b"]).argmax(axis=1)
        predicted = np.array(model["classes"][m])[best]
        assert (predicted == saved[f"{m}_pred"].to_numpy()).mean() > 0.995, m


def test_page_results_match_saved_metrics():
    shown = payload()["results"]["models"]
    neural = json.loads((ROOT / "artifacts/metrics_test.json").read_text(encoding="utf-8"))
    assert shown["mlp"]["f1"] == neural["model"]["test"]["mean_macro_f1"]
