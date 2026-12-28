"""Write app/model.js: both trained models in a form the web page can run.

    python -m cvss_neural final      (logs the network to MLflow)
    python app/export_model.py

The network is the registered MLflow model. The logistic regression is refitted with its
committed settings, which takes a few seconds and always gives the same model. Weights are rounded
to 8 bits, one scale per hidden unit or class, so the page downloads about 6 MB instead of 20.
"""

from __future__ import annotations

import argparse
import base64
import json
import tomllib
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from cvss_baselines.models import LogReg
from cvss_neural import METRICS
from cvss_neural.config import ROOT, load_config

OUT = ROOT / "app" / "model.js"
EXAMPLES = 6


def b64(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def to_8_bits(rows: np.ndarray) -> tuple[str, list[float]]:
    """Each row becomes whole numbers from -127 to 127 times its own scale."""
    scale = np.abs(rows).max(axis=1) / 127
    scale[scale == 0] = 1
    return b64(np.round(rows / scale[:, None]).astype(np.int8)), scale.tolist()


def network(model) -> dict:
    weights = {k: v.numpy() for k, v in model.net.state_dict().items()}
    hidden, scale = to_8_bits(weights["shared.0.weight"])
    return {
        "hidden": hidden, "scale": scale, "bias": weights["shared.0.bias"].tolist(),
        "heads": {
            m: {"classes": model.classes[m], "weight": weights[f"heads.{m}.weight"].tolist(),
                "bias": weights[f"heads.{m}.bias"].tolist()}
            for m in METRICS
        },
    }


def logistic(train: pd.DataFrame, classes: dict, terms: list[str], idf: np.ndarray) -> dict:
    params = json.loads((ROOT / "config/baseline_params.json").read_text(encoding="utf-8"))
    cfg = tomllib.loads((ROOT / "config/baselines.toml").read_text(encoding="utf-8"))
    model = LogReg(cfg, params, classes).fit(train)
    position = {term: i for i, term in enumerate(terms)}
    columns = np.array([position[t] for t in model.vectorizer.get_feature_names_out()])
    if not np.allclose(model.vectorizer.idf_, idf[columns]):
        raise SystemExit("the two models weigh terms differently; the page assumes one idf table")
    known = np.zeros(len(terms), dtype=np.int8)
    known[columns] = 1
    heads = {}
    for m, classifier in model.classifiers.items():
        full = np.zeros((len(classifier.coef_), len(terms)))
        full[:, columns] = classifier.coef_
        weight, scale = to_8_bits(full)
        heads[m] = {"classes": list(classifier.classes_), "weight": weight, "scale": scale,
                    "bias": classifier.intercept_.tolist()}
    return {"known": b64(known), "heads": heads}


def examples(test: pd.DataFrame) -> list[dict]:
    """Short test advisories with their published answer, half of them predicted wrongly."""
    saved = pd.read_parquet(ROOT / "artifacts/predictions_mlp_test.parquet").set_index("group_id")
    rows = test[test["text"].str.len().between(300, 1100)].set_index("group_id")
    right = sum(saved.loc[rows.index, f"{m}_pred"] == rows[m] for m in METRICS)
    chosen = [*rows[right == 8].index[: EXAMPLES // 2], *rows[right < 8].index[: EXAMPLES // 2]]
    return [
        {"id": g, "text": rows.loc[g, "text"],
         "published": {m: rows.loc[g, f"{m}_raw"] for m in METRICS}}
        for g in chosen
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--store", default="sqlite:///" + (ROOT / "mlflow.db").as_posix())
    args = parser.parse_args()
    mlflow.set_tracking_uri(args.store)
    name = load_config()["mlflow"]["registered_model"]
    model = mlflow.pyfunc.load_model(f"models:/{name}/latest").unwrap_python_model()

    data = pd.read_parquet(ROOT / "data/processed/cvss_v1.parquet")
    spec = json.loads((ROOT / "data/processed/label_spec.json").read_text(encoding="utf-8"))
    terms = model.vectorizer.get_feature_names_out().tolist()
    idf = model.vectorizer.idf_
    page = {
        "terms": "\n".join(terms), "idf": b64(idf.astype(np.float32)),
        "members": {m: spec[m]["classes"] for m in METRICS},
        "mlp": network(model),
        "logreg": logistic(data[data["split"] == "train"], model.classes, terms, idf),
        "examples": examples(data[data["split"] == "test"]),
    }
    text = "globalThis.CVSS_MODEL = " + json.dumps(page, separators=(",", ":")) + ";\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"{OUT}: {OUT.stat().st_size / 1e6:.1f} MB, {len(terms):,} terms")


if __name__ == "__main__":
    main()
