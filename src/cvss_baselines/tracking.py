"""Log baseline experiments to the project's local MLflow store (the neural track's set-up)."""

from __future__ import annotations

from pathlib import Path

import mlflow
import pandas as pd

from cvss_neural import METRICS
from cvss_neural.config import ROOT
from cvss_neural.tracking import git_commit, setup


def _shared(cfg: dict, params: dict) -> dict:
    return {
        "dataset_sha256": params["dataset_sha256"],
        "git_commit": git_commit(),
        "ngram_max": cfg["tfidf"]["ngram_max"],
        "min_df": cfg["tfidf"]["min_df"],
        "class_weight": cfg["logreg"]["class_weight"],
    }


def _chosen(params: dict) -> dict:
    return {
        "max_features": params["max_features"],
        **{f"C_{m}": params["C"][m] for m in METRICS},
    }


def log_tuning(cfg: dict, params: dict, table: pd.DataFrame, root: Path = ROOT) -> None:
    """One parent run with the selection and one nested run per setting tried."""
    setup(cfg, root)
    with mlflow.start_run(run_name="baseline-tuning"):
        mlflow.set_tag("role", "baseline_tuning")
        mlflow.log_params({**_shared(cfg, params), **_chosen(params)})
        mlflow.log_metric("val_mean_macro_f1", params["val_mean_macro_f1"])
        mlflow.log_metrics({f"val_macro_f1_{m}": params["val_macro_f1"][m] for m in METRICS})
        for (size, c), rows in table.groupby(["max_features", "C"]):
            with mlflow.start_run(run_name=f"logreg-{size}-C{c:g}", nested=True):
                mlflow.set_tag("role", "baseline_trial")
                mlflow.log_params({"max_features": size, "C": c})
                scores = rows.set_index("metric")["val_macro_f1"]
                mlflow.log_metric("val_mean_macro_f1", scores.mean())
                mlflow.log_metrics({f"val_macro_f1_{m}": scores[m] for m in METRICS})


def log_final(cfg: dict, params: dict, report: dict, folder: Path, root: Path = ROOT) -> None:
    """One run per baseline with its test metrics and its files from the output package."""
    setup(cfg, root)
    for name, result in report["models"].items():
        with mlflow.start_run(run_name=name):
            mlflow.set_tag("role", "baseline_final")
            mlflow.log_params(
                {**_shared(cfg, params), **_chosen(params)}
                if name == "logreg"
                else {"dataset_sha256": params["dataset_sha256"], "git_commit": git_commit()}
            )
            for key in ("mean_macro_f1", "exact_vector_match", "coverage", "mean_width"):
                mlflow.log_metric(f"test_{key}", result[key])
            for m in METRICS:
                for key, value in result["per_metric"][m].items():
                    mlflow.log_metric(f"test_{key}_{m}", value)
            for path in sorted(Path(folder).iterdir()):
                if name in path.name or path.name in ("baseline.json", "results.md"):
                    mlflow.log_artifact(str(path))
