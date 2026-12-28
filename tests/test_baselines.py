"""Majority and logistic regression baselines on small synthetic data."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import synthetic_dataset

from cvss_baselines import cli, models, output, tuning
from cvss_neural import METRICS
from cvss_neural.data import sha256_file
from cvss_neural.metrics import majority_predictions
from r2r_project.integration import baseline_files

CFG = {
    "tfidf": {"ngram_max": 2, "min_df": 1},
    "logreg": {"class_weight": "balanced", "max_iter": 1000},
    "search": {"max_features": [20, 200], "C": [0.1, 1.0]},
    "mlflow": {"tracking_uri": "sqlite:///mlflow.db", "experiment": "test-baselines"},
}


def write_data(folder, df, classes):
    folder.mkdir(parents=True, exist_ok=True)
    df.to_parquet(folder / "cvss_v1.parquet", index=False)
    spec = {m: {"classes": {c: c.split("+") for c in classes[m]}} for m in METRICS}
    (folder / "label_spec.json").write_text(json.dumps(spec))
    manifest = {"dataset": "cvss_v1.parquet",
                "dataset_sha256": sha256_file(folder / "cvss_v1.parquet")}
    (folder / "MANIFEST.json").write_text(json.dumps(manifest))
    return SimpleNamespace(spec=spec, manifest=manifest,
                           test_ids=set(df.loc[df.split == "test", "group_id"]))


def params_for(bundle, **changes):
    return {"dataset_sha256": bundle.manifest["dataset_sha256"], "max_features": 200,
            "C": dict.fromkeys(METRICS, 1.0), **changes}


@pytest.fixture
def data():
    """AV=L is merged into L+P, as in the real label spec. Network rows get a changed scope,
    because the shared synthetic data has only one scope value and nothing to learn there."""
    df, classes = synthetic_dataset()
    df.loc[df.AV == "N", "S"] = "C"
    classes["S"] = ["C", "U"]
    for m in METRICS:
        df[f"{m}_raw"] = df[m]
    df["AV"] = df["AV"].replace("L", "L+P")
    classes["AV"] = ["L+P", "N"]
    return df, classes


@pytest.fixture
def ready(tmp_path, data):
    return tmp_path / "data", write_data(tmp_path / "data", *data)


# --- majority ---------------------------------------------------------------------------------

def test_majority_uses_training_counts_and_breaks_ties_alphabetically():
    train = pd.DataFrame({m: ["N", "H", "H", "N", "L"] for m in METRICS})
    test = pd.DataFrame({"group_id": ["a", "b"], "split": "test"})
    pred = models.majority(train, test)
    assert (pred[[f"{m}_pred" for m in METRICS]] == "H").all().all()
    assert pred.model_name.tolist() == ["majority"] * 2


def test_majority_agrees_with_the_independent_neural_track_version(data):
    df, _ = data
    train, test = df[df.split == "train"], df[df.split == "test"]
    ours = models.majority(train, test)[[f"{m}_pred" for m in METRICS]]
    assert (ours.to_numpy() == majority_predictions(train, len(test)).to_numpy()).all()


# --- logistic regression ----------------------------------------------------------------------

def fit(data, params=None):
    df, classes = data
    train = df[df.split == "train"]
    params = params or {"max_features": 200, "C": dict.fromkeys(METRICS, 1.0)}
    return models.LogReg(CFG, params, classes).fit(train), df[df.split == "test"]


def test_logreg_learns_and_gives_valid_probabilities(data):
    model, test = fit(data)
    pred = model.predict(test)
    for m in METRICS:
        columns = [f"{m}_prob_{c}" for c in data[1][m]]
        assert pred[f"{m}_pred"].tolist() == test[m].tolist()
        assert np.allclose(pred[columns].sum(axis=1), 1)
        assert (np.array(data[1][m])[pred[columns].to_numpy().argmax(1)] == pred[f"{m}_pred"]).all()


def test_vocabulary_comes_from_training_text_only(data):
    df = data[0].copy()
    df.loc[df.split != "train", "text"] += " heldoutword"
    model, _ = fit((df, data[1]))
    assert "remote" in model.vectorizer.vocabulary_
    assert "heldoutword" not in model.vectorizer.vocabulary_


def test_vocabulary_ties_are_broken_alphabetically():
    """scikit-learn leaves ties at the max_features cutoff to an unstable sort, whose result
    depends on the processor. Here 2,000 words appear twice and compete for 1,000 places."""
    counts = {f"w{i:04d}": 2 if i % 3 else 3 + i % 5 for i in range(3000)}
    text = pd.Series([" ".join(word for word, n in counts.items() for _ in range(n))])
    frequent = [word for word, n in counts.items() if n > 2]
    tied = [word for word, n in counts.items() if n == 2]
    cfg = {"tfidf": {"ngram_max": 1, "min_df": 1}}
    vectorizer = models.fit_vectorizer(cfg, len(frequent) + 1000, text)
    assert sorted(vectorizer.vocabulary_) == sorted(frequent + tied[:1000])


def test_vocabulary_without_ties_matches_scikit_learn(data):
    from sklearn.feature_extraction.text import TfidfVectorizer

    text = data[0].text
    options = {"ngram_range": (1, 2), "sublinear_tf": True, "strip_accents": "unicode"}
    theirs = TfidfVectorizer(min_df=1, max_features=100_000, **options).fit(text)
    ours = models.fit_vectorizer(CFG, 100_000, text)
    assert ours.vocabulary_ == theirs.vocabulary_
    assert (ours.transform(text) != theirs.transform(text)).nnz == 0


def test_predictions_do_not_depend_on_anything_but_text(data):
    model, test = fit(data)
    blind = test[["group_id", "split", "text"]]
    pd.testing.assert_frame_equal(model.predict(blind), model.predict(test))


def test_each_metric_uses_its_own_regularisation(data):
    c = {m: 0.1 * (i + 1) for i, m in enumerate(METRICS)}
    model, _ = fit(data, {"max_features": 200, "C": c})
    assert {m: clf.C for m, clf in model.classifiers.items()} == c


def test_training_data_without_every_class_is_an_error(data):
    df, classes = data
    with pytest.raises(ValueError, match="^AV: "):
        fit((df, {**classes, "AV": ["A", "L+P", "N"]}))


# --- choosing settings ------------------------------------------------------------------------

def test_selection_takes_best_c_per_metric_then_best_vocabulary():
    rows = []
    for size, bonus in ((20, 0.0), (200, 0.05)):
        for c in (0.1, 1.0, 10.0):
            for m in METRICS:
                best = 10.0 if m == "AV" else 0.1
                rows.append((size, c, m, 0.5 + bonus + (0.1 if c == best else 0)))
    table = pd.DataFrame(rows, columns=["max_features", "C", "metric", "val_macro_f1"])
    chosen = tuning.select(table)
    assert chosen["max_features"] == 200
    assert chosen["C"] == {**dict.fromkeys(METRICS, 0.1), "AV": 10.0}
    assert chosen["val_mean_macro_f1"] == pytest.approx(0.65)


def test_selection_ties_go_to_the_simpler_model():
    table = pd.DataFrame(
        [(size, c, m, 0.5) for size in (200, 20) for c in (1.0, 0.1) for m in METRICS],
        columns=["max_features", "C", "metric", "val_macro_f1"],
    )
    chosen = tuning.select(table)
    assert chosen["max_features"] == 20 and set(chosen["C"].values()) == {0.1}


def test_tuning_never_loads_the_test_split(ready, monkeypatch):
    asked = []
    original = tuning.load_dataset
    monkeypatch.setattr(tuning, "load_dataset",
                        lambda splits, folder: asked.append(splits) or original(splits, folder))
    params, table = tuning.run(CFG, ready[0])
    assert asked == [("train", "val")]
    assert len(table) == 2 * 2 * len(METRICS)
    assert params["dataset_sha256"] == ready[1].manifest["dataset_sha256"]


# --- output package ---------------------------------------------------------------------------

def test_package_passes_the_team_contract(ready, tmp_path):
    folder, bundle = ready
    report = output.build(CFG, params_for(bundle), folder, tmp_path / "out")
    checked, paths = baseline_files(tmp_path / "out", bundle)
    assert checked == json.loads(json.dumps(report))
    assert set(paths) == {"majority", "logreg"}
    logreg = report["models"]["logreg"]
    assert logreg["mean_macro_f1"] == logreg["exact_vector_match"] == logreg["coverage"] == 1.0
    # Half the test rows are AV=L+P, so half have a range and no exact score.
    details = pd.read_csv(tmp_path / "out" / "scores_logreg_test.csv")
    assert details.score_exact.isna().mean() == logreg["merged_ranges"]["share"] == 0.5
    assert logreg["mean_width"] > 0


def test_scores_stay_with_their_advisory(ready, tmp_path, data):
    """Published scores are matched by group_id, not by accident of row order."""
    folder, bundle = ready
    output.build(CFG, params_for(bundle), folder, tmp_path / "out")
    details = pd.read_csv(tmp_path / "out" / "scores_logreg_test.csv").set_index("group_id")
    raw = data[0].set_index("group_id").AV_raw.loc[details.index]
    # From cvss31_all_vectors.csv: N/L/N/N/C/H/H/H and L/H/L/R/U/L/N/N.
    assert (details.score_true == raw.map({"N": 10.0, "L": 2.2})).all()


def test_same_input_gives_identical_files(ready, tmp_path):
    folder, bundle = ready
    for name in ("one", "two"):
        output.build(CFG, params_for(bundle), folder, tmp_path / name)
    names = sorted(p.name for p in (tmp_path / "one").iterdir())
    assert names == sorted(p.name for p in (tmp_path / "two").iterdir())
    assert all((tmp_path / "one" / n).read_bytes() == (tmp_path / "two" / n).read_bytes()
               for n in names)


def test_settings_chosen_on_other_data_are_refused(ready, tmp_path):
    with pytest.raises(ValueError, match="--tune"):
        output.build(CFG, params_for(ready[1], dataset_sha256="old"), ready[0], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_rebuild_replaces_the_old_package_completely(ready, tmp_path):
    folder, bundle = ready
    output.build(CFG, params_for(bundle), folder, tmp_path / "out")
    (tmp_path / "out" / "stale.txt").write_text("old")
    output.build(CFG, params_for(bundle), folder, tmp_path / "out")
    assert not (tmp_path / "out" / "stale.txt").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data", "out"]


def test_a_folder_that_is_not_ours_is_never_replaced(ready, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "thesis.docx").write_text("precious")
    with pytest.raises(ValueError, match="not a baseline package"):
        output.build(CFG, params_for(ready[1]), ready[0], tmp_path / "out")
    assert (tmp_path / "out" / "thesis.docx").read_text() == "precious"


def test_a_failed_build_keeps_the_old_package(ready, tmp_path, monkeypatch):
    folder, bundle = ready
    output.build(CFG, params_for(bundle), folder, tmp_path / "out")
    before = {p.name: p.read_bytes() for p in (tmp_path / "out").iterdir()}
    monkeypatch.setattr(output, "results_markdown", lambda report: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        output.build(CFG, params_for(bundle), folder, tmp_path / "out")
    assert before == {p.name: p.read_bytes() for p in (tmp_path / "out").iterdir()}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data", "out"]


# --- command line and MLflow ------------------------------------------------------------------

def test_help_has_no_side_effects(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as stop:
        cli.main(["--help"])
    assert stop.value.code == 0 and "--output-dir" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_runs_are_logged_to_mlflow(ready, tmp_path):
    import mlflow

    from cvss_baselines import tracking

    folder, _ = ready
    params, table = tuning.run(CFG, folder)
    report = output.build(CFG, params, folder, tmp_path / "out")
    try:
        tracking.log_tuning(CFG, params, table, root=tmp_path)
        tracking.log_final(CFG, params, report, tmp_path / "out", root=tmp_path)
        runs = mlflow.search_runs(experiment_names=["test-baselines"])
    finally:
        mlflow.set_tracking_uri(None)
    assert sorted(runs["tags.role"]) == sorted(
        ["baseline_tuning", *["baseline_trial"] * 4, "baseline_final", "baseline_final"])
    final = runs[runs["tags.role"] == "baseline_final"].set_index("tags.mlflow.runName")
    assert final.loc["logreg", "metrics.test_mean_macro_f1"] == 1.0
    assert final.loc["logreg", "params.C_AV"] == str(params["C"]["AV"])
    assert final.loc["majority", "params.dataset_sha256"] == params["dataset_sha256"]
