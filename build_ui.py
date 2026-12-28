"""Build web/index.html, a self-contained dashboard that runs the trained network in the browser.

Needs a locally trained model:  python -m cvss_neural final
Then:                           python web/build_ui.py
The first-layer weights are stored as 8-bit integers to keep the page small.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from cvss_baselines.ranges import score_range
from cvss_neural import METRICS
from cvss_neural.scrub import PATTERNS, SECRETS

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


def b64(array: np.ndarray) -> str:
    return base64.b64encode(array.tobytes()).decode("ascii")


def model_dir() -> Path:
    found = sorted((ROOT / "mlartifacts").rglob("weights.pt"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise SystemExit("No trained model. Run: python -m cvss_neural final")
    return found[-1].parent


def export_model() -> dict:
    folder = model_dir()
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    vec = joblib.load(folder / "vectorizer.joblib")
    state = torch.load(folder / "weights.pt", weights_only=True)
    first = state["shared.0.weight"].numpy().T  # one row of 128 weights per word
    scale = np.maximum(np.abs(first).max(axis=1), 1e-12) / 127
    return {
        "vocab": "\n".join(sorted(vec.vocabulary_, key=vec.vocabulary_.get)),
        "idf": b64(vec.idf_.astype("<f4")),
        "scale": b64(scale.astype("<f4")),
        "weights": b64(np.round(first / scale[:, None]).astype("i1")),
        "bias": state["shared.0.bias"].tolist(),
        "heads": {m: {"w": state[f"heads.{m}.weight"].tolist(),
                      "b": state[f"heads.{m}.bias"].tolist()} for m in METRICS},
        "classes": meta["classes"],
        "hidden": meta["hidden"],
    }


def read_json(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def results() -> dict:
    neural = read_json("artifacts/metrics_test.json")
    base = read_json("outputs/baselines/baseline.json")["models"]
    r2r = pd.read_csv(ROOT / "evaluation/reports/r2r/summary.csv")
    models = {name: {"f1": base[name]["mean_macro_f1"], "exact": base[name]["exact_vector_match"],
                     "per": {m: base[name]["per_metric"][m]["macro_f1"] for m in METRICS}}
              for name in ("majority", "logreg")}
    test = neural["model"]["test"]
    models["mlp"] = {"f1": test["mean_macro_f1"], "exact": test["exact_vector_match"],
                     "per": {m: test["per_metric"][m]["macro_f1"] for m in METRICS}}
    data = pd.read_parquet(ROOT / "data/processed/cvss_v1.parquet")
    dates = pd.to_datetime(data.published_at, utc=True)
    splits = [{"name": s, "rows": int((data.split == s).sum()),
               "from": str(dates[data.split == s].min().date()),
               "to": str(dates[data.split == s].max().date())} for s in ("train", "val", "test")]
    return {"models": models, "splits": splits, "rows": len(data),
            "r2r": r2r.to_dict("records"), "params": neural["params"]}


def examples() -> list[dict]:
    """Test-period advisories the model never saw: short, readable and varied."""
    data = pd.read_parquet(ROOT / "data/processed/cvss_v1.parquet")
    spec = read_json("artifacts/label_spec.json")
    test = data[(data.split == "test") & data.text.str.len().between(250, 700)
                & ~data.text.str.contains("marked as|severity|rated", case=False)]
    picked = []
    for words in ("cross-site scripting", "denial of service", "path traversal",
                  "SQL injection", "remote code execution"):
        hit = test[test.text.str.contains(words, case=False, regex=False)].sort_values("group_id")
        if len(hit):
            row = hit.iloc[0]
            truth = {m: spec[m]["map"][row[f"{m}_raw"]] for m in METRICS}
            low, high = score_range({m: row[f"{m}_raw"] for m in METRICS}, spec)
            picked.append({"id": row.group_id, "label": words[0].upper() + words[1:],
                           "text": row.text, "truth": truth, "score": [low, high]})
    return picked


def main() -> None:
    patterns = lambda items: [[p.pattern, "gi" if p.flags & re.IGNORECASE else "g"] for p in items]
    payload = {"model": export_model(), "results": results(), "examples": examples(),
               "secrets": patterns(SECRETS), "scrub": patterns(PATTERNS)}
    text = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    page = (WEB / "template.html").read_text(encoding="utf-8").replace("__DATA__", text)
    (WEB / "index.html").write_text(page, encoding="utf-8", newline="\n")
    print(f"web/index.html: {len(page) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
