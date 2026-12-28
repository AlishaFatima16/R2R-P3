"""MLflow logs parameters, per-epoch metrics and a registered, loadable model;
tuning never loads the test split."""

import copy

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from cvss_neural import METRICS, tune
from cvss_neural.features import encode_labels, fit_vectorizer
from cvss_neural.tracking import log_text_model, setup
from cvss_neural.train import fit
from conftest import synthetic_dataset


def _cfg(cfg, tmp_path):
    c = copy.deepcopy(cfg)
    c["mlflow"].update(tracking_uri=f"sqlite:///{(tmp_path / 'm.db').as_posix()}", experiment="test-exp",
                       registered_model="test-model")
    return c


def test_two_epoch_run_logs_params_metrics_and_model(tmp_path, cfg):
    c = _cfg(cfg, tmp_path)
    setup(c, root=tmp_path)
    df, classes = synthetic_dataset()
    tr, va = df[df.split == "train"], df[df.split == "val"]
    vec = fit_vectorizer(tr["text"], 500, 1, 1)
    params = {"hidden": 16, "dropout": 0.1, "lr": 1e-2, "weight_decay": 0.0}
    c["train"].update(max_epochs=2, patience=5)
    with mlflow.start_run() as run:
        mlflow.log_params(params)
        res = fit(params, vec.transform(tr["text"]), encode_labels(tr, classes),
                  vec.transform(va["text"]), encode_labels(va, classes), classes, c["train"],
                  on_epoch=lambda e, logs: mlflow.log_metrics(logs, step=e))
        log_text_model(res.model, vec, params, classes, tmp_path / "w", "test-model")
    client = MlflowClient()
    r = client.get_run(run.info.run_id)
    assert r.data.params["hidden"] == "16"
    assert len(client.get_metric_history(run.info.run_id, "val_macro_f1_mean")) == 2
    assert len(client.get_metric_history(run.info.run_id, "train_loss")) == 2
    model = mlflow.pyfunc.load_model("models:/test-model/1")
    out = model.predict(pd.DataFrame({"text": ["remote network request", "local file user opens"]}))
    assert list(out["AV_pred"]) == ["N", "L"]
    assert {f"{m}_pred" for m in METRICS} <= set(out.columns)


def test_tuning_never_loads_the_test_split(tmp_path, cfg, monkeypatch):
    c = _cfg(cfg, tmp_path)
    setup(c, root=tmp_path)
    df, classes = synthetic_dataset()
    spec = {m: {"classes": {k: [k] for k in classes[m]}} for m in METRICS}
    requested = []

    def fake_load(splits, *a, **k):
        requested.append(splits)
        return df[df["split"].isin(splits)].reset_index(drop=True), spec, {"dataset_sha256": "x"}

    monkeypatch.setattr(tune, "load_dataset", fake_load)
    monkeypatch.setattr(tune, "ARTIFACTS", tmp_path / "art")
    c["tfidf"].update(min_df=1)
    best = tune.run_tuning(c, n_trials=2)
    assert requested == [("train", "val")]
    assert (tmp_path / "art" / "best_params.json").exists() and best["trials"] == 2
    exp = mlflow.get_experiment_by_name("test-exp")
    runs = mlflow.search_runs([exp.experiment_id])
    assert (runs["tags.role"] == "optuna_trial").sum() == 2 and (runs["tags.role"] == "optuna_study").sum() == 1


def test_inference_text_is_cleaned_like_training_text():
    from cvss_neural.tracking import CvssTextModel

    class Spy:
        def transform(self, texts):
            self.seen = list(texts)
            raise StopIteration

    model = CvssTextModel()
    model.vectorizer = Spy()
    try:
        model.predict(None, ["SQL injection. CVSS:3.1/AV:N/AC:L critical severity " + "a " * 4000])
    except StopIteration:
        pass
    text = model.vectorizer.seen[0]
    assert "CVSS" not in text and "severity" not in text and len(text) <= 4000
