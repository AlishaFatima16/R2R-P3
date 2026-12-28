"""The committed dashboard must carry the same model and results as the saved files."""

import base64
import importlib.util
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


def build_module():
    spec = importlib.util.spec_from_file_location("build_ui", ROOT / "web" / "build_ui.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_page_is_current_with_its_template_and_self_contained():
    """web/index.html must be exactly template + fonts + the data it carries (no stale UI)."""
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    build = build_module()
    assert page == build.render(build.embedded_payload())
    for placeholder in ("__DATA__", "__FONT_SANS__", "__FONT_MONO__"):
        assert placeholder not in page
    assert page.count("data:font/woff2;base64,") == 2
    assert "SIL OPEN FONT LICENSE Version 1.1" in (ROOT / "web" / "fonts" / "OFL.txt").read_text(encoding="utf-8")
    assert "SIL Open Font License 1.1" in page  # the notice travels with the embedded fonts


def test_first_screen_explains_the_tool_in_plain_english():
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "What this tool does" in page
    assert "estimates how serious the flaw is" in page
    assert "A person still checks every result" in page
