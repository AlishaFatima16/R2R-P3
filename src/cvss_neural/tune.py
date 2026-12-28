"""Hyperparameter tuning with Optuna. Uses the train and validation splits ONLY.

Each trial is a nested MLflow run (parameters + per-epoch metrics). Optuna's TPE sampler
proposes parameters; the median pruner stops trials whose validation score at an epoch is below
the median of earlier trials at the same epoch.
"""

from __future__ import annotations

import json

import mlflow
import optuna

from .config import ARTIFACTS, load_config
from .dataset import load_dataset
from .features import classes_from_spec, encode_labels, fit_vectorizer
from .train import fit


def suggest(trial: optuna.Trial) -> dict:
    return {"hidden": trial.suggest_categorical("hidden", [64, 128, 256]),
            "dropout": trial.suggest_float("dropout", 0.2, 0.6),
            "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True),
            "max_features": trial.suggest_categorical("max_features", [10000, 30000, 50000])}


def run_tuning(cfg: dict, n_trials: int | None = None) -> dict:
    df, spec, manifest = load_dataset(("train", "val"))          # the test split is never loaded
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]
    classes = classes_from_spec(spec)
    y_tr, y_va = encode_labels(train, classes), encode_labels(val, classes)
    vec_cache: dict[int, tuple] = {}

    def features(max_features: int):
        if max_features not in vec_cache:
            t = cfg["tfidf"]
            vec = fit_vectorizer(train["text"], max_features, t["ngram_max"], t["min_df"])
            vec_cache[max_features] = (vec.transform(train["text"]), vec.transform(val["text"]))
        return vec_cache[max_features]

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial)
        X_tr, X_va = features(params["max_features"])
        pruned = False
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.set_tag("role", "optuna_trial")
            mlflow.log_params(params)

            def on_epoch(epoch, logs):
                mlflow.log_metrics(logs, step=epoch)
                trial.report(logs["val_macro_f1_mean"], epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            try:
                res = fit(params, X_tr, y_tr, X_va, y_va, classes, cfg["train"], on_epoch)
            except optuna.TrialPruned:
                pruned = True
                mlflow.set_tag("pruned", "true")
                mlflow.end_run(status="KILLED")      # stopped on purpose, not a failure
            else:
                mlflow.log_metrics({"best_val_macro_f1_mean": res.best_val_macro_f1,
                                    "best_epoch": res.best_epoch})
        if pruned:
            raise optuna.TrialPruned()
        return res.best_val_macro_f1

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=cfg["tune"]["seed"]),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5))
    with mlflow.start_run(run_name="optuna-study"):
        mlflow.set_tag("role", "optuna_study")
        mlflow.log_params({"n_trials": n_trials or cfg["tune"]["n_trials"],
                           "dataset_sha256": manifest["dataset_sha256"]})
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study.optimize(objective, n_trials=n_trials or cfg["tune"]["n_trials"])
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_val_macro_f1_mean", study.best_value)
        pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
        mlflow.log_metric("pruned_trials", pruned)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    best = {"params": study.best_params, "val_macro_f1_mean": study.best_value,
            "trials": len(study.trials), "pruned": pruned}
    (ARTIFACTS / "best_params.json").write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")
    print(f"best validation macro-F1 {study.best_value:.3f} with {study.best_params}")
    return best


if __name__ == "__main__":
    from .tracking import setup
    c = load_config()
    setup(c)
    run_tuning(c)
