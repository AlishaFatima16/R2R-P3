"""Member D: exercise the real input interface and break one invariant at a time."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cvss_neural import METRICS
from cvss_neural.config import ROOT, load_config
from r2r_project import contracts
from r2r_project.integration import check_scores


@pytest.fixture(scope="module")
def frozen_bundle():
    return contracts.validate()


def test_committed_contract(frozen_bundle):
    b = frozen_bundle
    assert b.manifest["split_rows"] == {"train": 4311, "val": 924, "test": 924}
    assert len(b.test_ids) == 924
    assert b.spec["AV"]["classes"]["L+P"] == ["L", "P"]
    assert b.results["model"]["test"]["mean_macro_f1"] == pytest.approx(0.61929248, abs=1e-6)
    assert b.results["model"]["test"]["exact_vector_match"] == pytest.approx(0.17424242, abs=1e-6)


@pytest.fixture
def example(frozen_bundle):
    spec = frozen_bundle.spec
    frame = pd.DataFrame(
        dict(group_id=["fixture-one", "fixture-two"], split="test", model_name="candidate")
    )
    for metric in METRICS:
        labels = sorted(spec[metric]["classes"])
        frame[metric + "_pred"] = [labels[0], labels[-1]]
        for label in labels:
            frame[f"{metric}_prob_{label}"] = frame[metric + "_pred"].eq(label).astype(float)
    frame.loc[1, "AV_pred"] = "L+P"
    for name in frame.filter(regex="^AV_prob_"):
        frame.loc[1, name] = float(name == "AV_prob_L+P")
    return frame, spec


def check(frame, spec):
    contracts.validate_predictions(
        frame, {"fixture-one", "fixture-two"}, spec, "candidate", probabilities=True
    )


def test_compatible_dataframe(example):
    df, spec = example
    check(df.iloc[::-1], spec)
    plain = df.drop(columns=df.filter(regex="_prob_").columns)
    contracts.validate_predictions(plain, set(df.group_id), spec, "candidate")


@pytest.mark.parametrize(
    ("column", "bad"),
    [
        ("group_id", "fixture-one"),
        ("group_id", "unexpected-id"),
        ("group_id", None),
        ("group_id", 17),
        ("split", "train"),
        ("model_name", "other"),
        ("AV_pred", "P"),
        ("AV_pred", "L"),
        ("AV_pred", "L+P+N"),
        ("AC_pred", "unknown"),
        ("A_pred", None),
        ("AV_prob_N", -0.1),
        ("AV_prob_N", 1.2),
        ("AV_prob_N", np.nan),
        ("AV_prob_N", np.inf),
        ("AV_prob_N", "1.0"),
        ("AV_prob_A", True),
        ("AV_prob_L+P", 0.42),
    ],
)
def test_bad_values(example, column, bad):
    df, spec = example
    if isinstance(bad, (bool, str, int)):
        df[column] = df[column].astype(object)
    df.loc[1, column] = bad
    with pytest.raises(ValueError):
        check(df, spec)


def test_invalid_probability_or_model_keys(example):
    df, spec = example
    for invalid in (
        df.iloc[:1],
        df.drop(columns="S_pred"),
        df.drop(columns="AV_prob_N"),
        df.assign(AV_prob_L=0.0),
        df.assign(vector="bad"),
        pd.concat([df, df.iloc[:1]]),
    ):
        with pytest.raises(ValueError):
            check(invalid, spec)
    df.loc[1, ["AV_prob_N", "AV_prob_L+P"]] = [0.8, 0.2]
    with pytest.raises(ValueError, match="argmax"):
        check(df, spec)


def test_merged_score_ranges(example):
    df, spec = example
    bounds = pd.DataFrame(dict(group_id=df.group_id, score_min=[4.0, 6.0], score_max=[4.0, 7.0]))
    check_scores(bounds.iloc[::-1], df, spec)
    for bad in (
        bounds.assign(score_max=[3, 7]),
        bounds.assign(score_min=[-1, 2]),
        bounds.assign(score_max=[4, 11]),
        bounds.assign(score_max=[5, 7]),
        bounds.iloc[:1],
        bounds.assign(score_min=[np.nan, 2]),
        bounds.assign(score_min=["3", "4"]),
        bounds.assign(score_min=True),
    ):
        with pytest.raises(ValueError):
            check_scores(bad, df, spec)


@pytest.mark.parametrize(
    "mutation", ["id", "source", "date", "split", "text", "tamper", "raw", "mapped"]
)
def test_chronology_and_leakage(frozen_bundle, mutation):
    b = frozen_bundle
    data = b.frame.copy()
    first = data.index[0]
    last = data.index[-1]
    if mutation == "id":
        data.loc[last, "group_id"] = data.loc[first, "group_id"]
    elif mutation == "source":
        data.loc[last, "record_ids"] = data.loc[first, "record_ids"]
    elif mutation == "date":
        data.loc[last, "published_at"] = data.loc[first, "published_at"] - pd.Timedelta(days=1)
    elif mutation == "split":
        data.loc[last, "split"] = "val"
    elif mutation == "text":
        data.loc[last, "text"] = data.loc[first, "text"]
    elif mutation == "tamper":
        data.loc[last, "text_hash"] = "changed"
    elif mutation == "raw":
        data.loc[first, "AV_raw"] = "?"
    else:
        data.loc[first, "AV"] = "?"
    with pytest.raises(ValueError):
        contracts.validate_rows(data, b.spec, load_config())


def test_train_spec_is_reconstructed(frozen_bundle):
    spec = deepcopy(frozen_bundle.spec)
    spec["AV"]["map"]["P"] = "P"
    with pytest.raises(ValueError, match="training"):
        contracts.validate_rows(frozen_bundle.frame, spec, load_config())


def test_stale_handoff_and_bad_digest(tmp_path):
    import shutil

    for folder in [contracts.DATA, Path("artifacts")]:
        target = tmp_path / folder
        target.mkdir(parents=True)
        for name in contracts.FILES:
            shutil.copyfile(ROOT / folder / name, target / name)
    (tmp_path / "config").mkdir()
    shutil.copyfile(ROOT / "config/neural.toml", tmp_path / "config/neural.toml")
    handoff = tmp_path / "artifacts" / "MANIFEST.json"
    original = handoff.read_bytes()
    handoff.write_text('{"rows": 1}')
    with pytest.raises(ValueError, match="metadata"):
        contracts.validate(tmp_path)
    handoff.write_bytes(original)
    (tmp_path / contracts.DATA / json.loads(original)["dataset"]).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA-256"):
        contracts.validate(tmp_path)


def test_inconsistent_metrics(frozen_bundle):
    b = frozen_bundle
    for key in ("dataset", "count", "matrix", "trial", "metric"):
        report = deepcopy(b.results)
        if key == "dataset":
            report["dataset"]["dataset_sha256"] = "bad"
        if key == "count":
            report["model"]["test"]["n"] += 1
        if key == "matrix":
            report["model"]["test"]["per_metric"]["AV"]["confusion_matrix"]["matrix"][0][0] = -1
        if key == "trial":
            report["params"] = {}
        if key == "metric":
            report["model"]["test"]["mean_macro_f1"] = 0.1
        with pytest.raises(ValueError):
            contracts.verify_results(report, b.best, b.manifest, b.spec)


def test_every_saved_result_is_pinned(tmp_path):
    import shutil

    frozen = ROOT / "config" / "handoff.sha256"
    (tmp_path / "config").mkdir()
    target = tmp_path / "config" / frozen.name
    shutil.copy2(frozen, target)
    for line in frozen.read_text().splitlines():
        name = line.split("  ")[1]
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, tmp_path / name)
    contracts.check_archive(tmp_path)
    path = tmp_path / "artifacts" / "metrics_test.json"
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    contracts.check_archive(tmp_path)
    path.write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        contracts.check_archive(tmp_path)
    target.write_text(frozen.read_text().splitlines()[0])
    with pytest.raises(ValueError, match="Incomplete"):
        contracts.check_archive(tmp_path)
