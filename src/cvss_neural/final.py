"""Train the final model with the best parameters and evaluate it ONCE on the test split.

This is the only module that loads the test split. It writes the handover package to
artifacts/ and logs everything to one MLflow run, including the registered model.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from . import METRICS
from .config import ARTIFACTS, DATA_DIR, load_config
from .dataset import load_dataset
from .features import classes_from_spec, encode_labels, fit_vectorizer
from .figures import confusion_grid, training_curves
from .metrics import majority_predictions, probs_to_frame, summarise
from .tracking import git_commit, log_text_model, setup
from .train import evaluate, fit


def best_params(cfg: dict) -> tuple[dict, str]:
    path = ARTIFACTS / "best_params.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["params"], "optuna"
    return dict(cfg["defaults"]), "defaults (no tuning run found)"


def _flat(summary: dict, prefix: str) -> dict:
    out = {f"{prefix}_mean_macro_f1": summary["mean_macro_f1"],
           f"{prefix}_exact_vector_match": summary["exact_vector_match"]}
    for m in METRICS:
        r = summary["per_metric"][m]
        out.update({f"{prefix}_macro_f1_{m}": r["macro_f1"], f"{prefix}_accuracy_{m}": r["accuracy"],
                    f"{prefix}_balanced_accuracy_{m}": r["balanced_accuracy"]})
    return out


def run_final(cfg: dict, out_dir: Path = ARTIFACTS, register: bool = True) -> dict:
    params, source = best_params(cfg)
    df, spec, manifest = load_dataset(("train", "val", "test"))
    train, val, test = (df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    classes = classes_from_spec(spec)
    t = cfg["tfidf"]
    vec = fit_vectorizer(train["text"], params["max_features"], t["ngram_max"], t["min_df"])
    X_tr, X_va, X_te = (vec.transform(d["text"]) for d in (train, val, test))
    y_tr, y_va = encode_labels(train, classes), encode_labels(val, classes)

    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    with mlflow.start_run(run_name="final") as run:
        mlflow.set_tag("role", "final")
        mlflow.log_params({**params, "params_source": source, "n_features": len(vec.vocabulary_),
                           "dataset_sha256": manifest["dataset_sha256"],
                           "snapshot_sha256": manifest["snapshot_sha256"], "git_commit": git_commit(),
                           "train_rows": len(train), "val_rows": len(val), "test_rows": len(test),
                           **{f"train_{k}": v for k, v in cfg["train"].items()}})
        res = fit(params, X_tr, y_tr, X_va, y_va, classes, cfg["train"],
                  on_epoch=lambda e, logs: mlflow.log_metrics(logs, step=e))

        # validation (already used for early stopping) and the single test evaluation
        val_sum = summarise(val, probs_to_frame(evaluate(res.model, X_va), classes)
                            .rename(columns={f"{m}_pred": m for m in METRICS}), classes)
        test_probs = evaluate(res.model, X_te)
        pred_frame = probs_to_frame(test_probs, classes)
        test_sum = summarise(test, pred_frame.rename(columns={f"{m}_pred": m for m in METRICS}), classes)
        base_val = summarise(val, majority_predictions(train, len(val)), classes)
        base_test = summarise(test, majority_predictions(train, len(test)), classes)

        mlflow.log_metrics({"best_epoch": res.best_epoch, **_flat(val_sum, "val"),
                            **_flat(test_sum, "test"), **_flat(base_test, "baseline_test")})
        results = {
            "params": params, "params_source": source, "best_epoch": res.best_epoch,
            "dataset": {k: manifest[k] for k in ("dataset_sha256", "snapshot_sha256", "rows",
                                                 "split_rows")},
            "model": {"validation": val_sum, "test": test_sum},
            "majority_baseline": {"validation": base_val, "test": base_test},
            "gain_over_baseline_test": {
                "mean_macro_f1": test_sum["mean_macro_f1"] - base_test["mean_macro_f1"],
                **{m: test_sum["per_metric"][m]["macro_f1"] - base_test["per_metric"][m]["macro_f1"]
                   for m in METRICS}},
            "mlflow_run_id": run.info.run_id,
        }
        (out_dir / "metrics_test.json").write_text(json.dumps(results, indent=2) + "\n",
                                                   encoding="utf-8")
        pd.concat([test[["group_id", "split"]], pred_frame], axis=1).assign(model_name="mlp").to_parquet(
            out_dir / "predictions_mlp_test.parquet", index=False)
        pd.DataFrame(res.history).to_csv(out_dir / "training_history.csv", index=False,
                                         lineterminator="\n")
        training_curves(res.history, res.best_epoch, out_dir / "figures" / "training_curves.png")
        confusion_grid(test_sum["per_metric"], out_dir / "figures" / "confusion_test.png",
                       "Test confusion matrices (counts; colour = share of the true class)")
        for name in ("cvss_v1.parquet", "MANIFEST.json", "label_spec.json", "prepare_summary.json"):
            shutil.copy2(DATA_DIR / name, out_dir / name)
        write_results_md(results, out_dir / "results.md")
        mlflow.log_artifacts(str(out_dir / "figures"), artifact_path="figures")
        for name in ("metrics_test.json", "label_spec.json", "MANIFEST.json", "results.md",
                     "training_history.csv"):
            mlflow.log_artifact(str(out_dir / name))
        with tempfile.TemporaryDirectory() as tmp:
            log_text_model(res.model, vec, params, classes, Path(tmp),
                           cfg["mlflow"]["registered_model"] if register else None)
    print(f"test mean macro-F1 {test_sum['mean_macro_f1']:.3f} "
          f"(majority baseline {base_test['mean_macro_f1']:.3f}); exact vector "
          f"{test_sum['exact_vector_match']:.3f} -> {out_dir}")
    return results


def _f(x):
    return f"{x:.3f}"


def write_results_md(r: dict, path: Path):
    mt, bt, mv = r["model"]["test"], r["majority_baseline"]["test"], r["model"]["validation"]
    lines = ["# Results (generated by `python -m cvss_neural final`; do not edit by hand)", "",
             f"Parameters ({r['params_source']}): `{json.dumps(r['params'])}`; best epoch "
             f"{r['best_epoch']}. Test rows: {mt['n']}.", "",
             "## Test set (evaluated once)", "",
             "| Metric | MLP macro-F1 | Majority macro-F1 | Gain | MLP accuracy | MLP balanced acc. |",
             "|---|---|---|---|---|---|"]
    for m in METRICS:
        a, b = mt["per_metric"][m], bt["per_metric"][m]
        lines.append(f"| {m} | {_f(a['macro_f1'])} | {_f(b['macro_f1'])} | "
                     f"{a['macro_f1'] - b['macro_f1']:+.3f} | {_f(a['accuracy'])} | "
                     f"{_f(a['balanced_accuracy'])} |")
    lines += [f"| **Mean** | **{_f(mt['mean_macro_f1'])}** | {_f(bt['mean_macro_f1'])} | "
              f"{mt['mean_macro_f1'] - bt['mean_macro_f1']:+.3f} | {_f(mt['mean_accuracy'])} | |", "",
              f"Exact vector match (all 8 right): MLP {_f(mt['exact_vector_match'])}, "
              f"majority {_f(bt['exact_vector_match'])}.", "",
              f"Validation mean macro-F1 (used for early stopping and tuning): {_f(mv['mean_macro_f1'])}.",
              "", "## Per-class recall on test", "", "| Metric | Class: recall (support) |", "|---|---|"]
    for m in METRICS:
        pc = mt["per_metric"][m]["per_class"]
        lines.append(f"| {m} | " + ", ".join(f"{c}: {_f(v['recall'])} ({v['support']})"
                                             for c, v in pc.items()) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    c = load_config()
    setup(c)
    run_final(c)
