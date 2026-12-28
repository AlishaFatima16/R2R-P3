"""Build web/index.html, a self-contained dashboard that runs the trained network in the browser.

Needs a locally trained model:  python -m cvss_neural final
Then:                           python web/build_ui.py
The first-layer weights are stored as 8-bit integers to keep the page small.

For a change to web/template.html only (no retraining), re-render the page from the data
already embedded in web/index.html:  python web/build_ui.py --reuse
"""

from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cvss_baselines.ranges import true_scores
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
    import joblib  # heavy imports only when a model is really exported
    import torch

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


def queue() -> list[dict]:
    """Test-period advisories the model never trained on, shown as the incoming queue."""
    data = pd.read_parquet(ROOT / "data/processed/cvss_v1.parquet")
    spec = read_json("artifacts/label_spec.json")
    test = data[data.split == "test"]
    truth_scores = dict(zip(test.group_id, true_scores(test), strict=True))
    items = []
    for row in test.to_dict("records"):
        published = float(truth_scores[row["group_id"]])
        items.append({"id": row["group_id"], "date": str(row["published_at"].date()),
                      "text": row["text"], "score": [published, published],
                      "truth": {m: spec[m]["map"][row[f"{m}_raw"]] for m in METRICS}})
    return items


def embedded_payload() -> dict:
    """The data already inside web/index.html, for rebuilding after a template-only change."""
    page = (WEB / "index.html").read_text(encoding="utf-8")
    found = re.search(r"^const D = (.*);$", page, re.MULTILINE)
    if not found:
        raise SystemExit("web/index.html has no embedded data to reuse")
    return json.loads(found.group(1))


def font_uri(name: str) -> str:
    """A self-hosted font (web/fonts, SIL OFL) as a data URI, so the page stays one file."""
    return "data:font/woff2;base64," + b64(np.frombuffer((WEB / "fonts" / name).read_bytes(), "u1"))


def render(payload: dict) -> str:
    """Fill web/template.html with the fonts and the data payload."""
    text = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    page = (WEB / "template.html").read_text(encoding="utf-8")
    # Fonts first: the data payload is advisory text and must never be searched for placeholders.
    page = page.replace("__FONT_SANS__", font_uri("geist.woff2"))
    return page.replace("__FONT_MONO__", font_uri("geist-mono.woff2")).replace("__DATA__", text)


def main() -> None:
    patterns = lambda items: [[p.pattern, "gi" if p.flags & re.IGNORECASE else "g"] for p in items]
    if "--reuse" in sys.argv[1:]:
        payload = embedded_payload()
    else:
        payload = {"model": export_model(), "results": results(), "queue": queue(),
                   "secrets": patterns(SECRETS), "scrub": patterns(PATTERNS)}
    page = render(payload)
    (WEB / "index.html").write_text(page, encoding="utf-8", newline="\n")
    print(f"web/index.html: {len(page) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
