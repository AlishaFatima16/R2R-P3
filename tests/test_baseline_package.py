"""The committed files in outputs/baselines/ must come from the committed code, data and settings."""

import json
import tomllib

import numpy as np
import pandas as pd
import pytest

from cvss_baselines import cli, output, tuning
from cvss_neural import METRICS
from cvss_neural.config import DATA_DIR
from cvss_neural.data import sha256_file

PARAMS = json.loads(cli.PARAMS.read_text(encoding="utf-8"))
SPEC = json.loads((DATA_DIR / "label_spec.json").read_text(encoding="utf-8"))
MODELS = ("majority", "logreg")


@pytest.fixture(scope="module")
def rebuilt(tmp_path_factory):
    cfg = tomllib.loads(cli.CONFIG.read_text(encoding="utf-8"))
    folder = tmp_path_factory.mktemp("rebuild") / "baselines"
    output.build(cfg, PARAMS, DATA_DIR, folder)
    return folder


def test_same_files(rebuilt):
    names = [sorted(p.name for p in folder.iterdir()) for folder in (rebuilt, cli.OUTPUT)]
    assert names[0] == names[1]


@pytest.mark.parametrize("name", MODELS)
def test_same_predictions(rebuilt, name):
    """Compared by value: another platform's maths library may change the last few digits."""
    old, new = (pd.read_parquet(d / f"predictions_{name}_test.parquet")
                for d in (cli.OUTPUT, rebuilt))
    pd.testing.assert_frame_equal(old, new, check_exact=False, rtol=0, atol=1e-4)


@pytest.mark.parametrize("name", MODELS)
def test_same_scores(rebuilt, name):
    for file, read in ((f"ranges_{name}_test.parquet", pd.read_parquet),
                       (f"scores_{name}_test.csv", pd.read_csv)):
        pd.testing.assert_frame_equal(read(cli.OUTPUT / file), read(rebuilt / file))


def test_report_matches_the_files_beside_it():
    report = json.loads((cli.OUTPUT / "baseline.json").read_text(encoding="utf-8"))
    for name in MODELS:
        path = cli.OUTPUT / f"predictions_{name}_test.parquet"
        assert report["prediction_sha256"][name] == sha256_file(path)
        scores = pd.read_csv(cli.OUTPUT / f"scores_{name}_test.csv")
        assert np.isclose(report["models"][name]["coverage"], scores.covered.mean())
    assert (cli.OUTPUT / "results.md").read_text(encoding="utf-8") == output.results_markdown(report)
    assert report["params"] == {k: PARAMS[k] for k in ("max_features", "C")}


def test_selected_settings_follow_from_the_saved_validation_scores():
    chosen = tuning.select(pd.read_csv(cli.TUNING))
    assert chosen["max_features"] == PARAMS["max_features"] and chosen["C"] == PARAMS["C"]


def test_no_exact_score_for_a_merged_label():
    pred = pd.read_parquet(cli.OUTPUT / "predictions_logreg_test.parquet").set_index("group_id")
    scores = pd.read_csv(cli.OUTPUT / "scores_logreg_test.csv").set_index("group_id")
    merged = pd.concat(
        [pred[f"{m}_pred"].map(lambda v, m=m: len(SPEC[m]["classes"][v]) > 1) for m in METRICS],
        axis=1,
    ).any(axis=1)
    assert merged.any()
    assert scores.score_exact.isna().equals(merged.loc[scores.index])
