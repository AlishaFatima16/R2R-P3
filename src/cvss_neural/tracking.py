"""MLflow set-up and the deployable model (pyfunc: raw text in, 8 predictions out).

Store: a local SQLite database (mlflow.db) plus an artifact folder (mlartifacts/) in the project
root. The model registry needs a database backend, which is why SQLite is used. No credentials.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import torch

from . import METRICS
from .config import ROOT


def setup(cfg: dict, root: Path = ROOT) -> str:
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")   # no usage data sent anywhere
    uri = cfg["mlflow"]["tracking_uri"]
    if uri.startswith("sqlite:///") and not Path(uri[len("sqlite:///"):]).is_absolute():
        uri = "sqlite:///" + (Path(root) / uri[len("sqlite:///"):]).as_posix()
    mlflow.set_tracking_uri(uri)
    name = cfg["mlflow"]["experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(Path(root) / "mlartifacts").resolve().as_uri())
    mlflow.set_experiment(name)
    return uri


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=10).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


MAX_TEXT_CHARS = 4000  # [prepare] max_text_chars in config/neural.toml


class CvssTextModel(mlflow.pyfunc.PythonModel):
    """Wraps the TF-IDF vectoriser and the network so the registered model takes raw text."""

    def load_context(self, context):
        from cvss_neural.model import MultiHeadMLP
        self.vectorizer = joblib.load(context.artifacts["vectorizer"])
        meta = json.loads(Path(context.artifacts["meta"]).read_text(encoding="utf-8"))
        self.classes = meta["classes"]
        self.net = MultiHeadMLP(meta["n_features"], meta["hidden"], meta["dropout"],
                                {m: len(self.classes[m]) for m in METRICS})
        self.net.load_state_dict(torch.load(context.artifacts["weights"], weights_only=True))
        self.net.eval()

    def predict(self, context, model_input, params=None):
        texts = model_input["text"] if isinstance(model_input, pd.DataFrame) else pd.Series(model_input)
        # the same cleaning and length limit as the training text
        from cvss_neural.scrub import scrub
        texts = [scrub(str(t))[:MAX_TEXT_CHARS] for t in texts]
        x = torch.from_numpy(np.asarray(self.vectorizer.transform(texts).todense(), dtype=np.float32))
        with torch.no_grad():
            out = self.net(x)
        cols = {}
        for m in METRICS:
            p = torch.softmax(out[m], dim=1).numpy()
            cols[f"{m}_pred"] = np.array(self.classes[m])[p.argmax(1)]
            cols[f"{m}_confidence"] = p.max(1)
        return pd.DataFrame(cols)


def log_text_model(model, vectorizer, params: dict, classes: dict, workdir: Path, register_as: str):
    workdir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, workdir / "vectorizer.joblib")
    torch.save(model.state_dict(), workdir / "weights.pt")
    meta = {"classes": classes, "n_features": len(vectorizer.vocabulary_),
            "hidden": params["hidden"], "dropout": params["dropout"]}
    (workdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    example = pd.DataFrame({"text": ["SQL injection in the login form allows an unauthenticated "
                                     "remote attacker to read the database."]})
    return mlflow.pyfunc.log_model(
        name="model", python_model=CvssTextModel(),
        artifacts={"vectorizer": str(workdir / "vectorizer.joblib"),
                   "weights": str(workdir / "weights.pt"), "meta": str(workdir / "meta.json")},
        code_paths=[str(Path(__file__).parent)], input_example=example,
        registered_model_name=register_as,
        pip_requirements=["torch", "scikit-learn", "pandas", "numpy", "joblib"])
