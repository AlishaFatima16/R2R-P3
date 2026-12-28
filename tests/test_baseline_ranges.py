"""Score ranges for merged labels. Expected scores come from FIRST's calculator table."""

from pathlib import Path

import pandas as pd
import pytest

from cvss_baselines.ranges import (
    score_predictions,
    score_range,
    summarise_scores,
    true_scores,
)
from cvss_neural import METRICS

OFFICIAL = pd.read_csv(Path(__file__).parent / "data" / "cvss31_all_vectors.csv").set_index(
    "vector"
)["base_score"]
VALUES = {"AV": "NALP", "AC": "LH", "PR": "NLH", "UI": "NR", "S": "UC", "C": "NLH", "I": "NLH",
          "A": "NLH"}


def make_spec(**merged):
    """Label spec in the format of data/processed/label_spec.json, unmerged unless told otherwise."""
    return {
        m: {"classes": merged.get(m, {v: [v] for v in VALUES[m]})} for m in METRICS
    }


SPEC = make_spec(AV={"N": ["N"], "A": ["A"], "L+P": ["L", "P"]})


def parse(vector):
    return dict(part.split(":") for part in vector.split("/"))


def predictions(*vectors):
    rows = [{f"{m}_pred": v for m, v in parse(vector).items()} for vector in vectors]
    return pd.DataFrame(rows).assign(group_id=[f"G{i}" for i in range(len(rows))])


def test_unmerged_vector_has_one_score():
    vector = "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"
    assert score_range(parse(vector), SPEC) == (OFFICIAL[vector], OFFICIAL[vector]) == (9.8, 9.8)


def test_merged_label_spans_its_members():
    rest = "/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"
    assert score_range(parse("AV:L+P" + rest), SPEC) == (
        OFFICIAL["AV:P" + rest],
        OFFICIAL["AV:L" + rest],
    ) == (6.8, 8.4)


def test_two_merged_metrics_use_every_combination():
    spec = make_spec(
        AV={"N": ["N"], "A": ["A"], "L+P": ["L", "P"]}, PR={"N": ["N"], "H+L": ["H", "L"]}
    )
    rest = "/UI:N/S:C/C:L/I:N/A:H"
    scores = [OFFICIAL[f"AV:{a}/AC:H/PR:{p}{rest}"] for a in "LP" for p in "HL"]
    assert score_range(parse("AV:L+P/AC:H/PR:H+L" + rest), spec) == (min(scores), max(scores))


def test_label_outside_the_spec_is_an_error():
    with pytest.raises(ValueError, match="^AV: "):
        score_range(parse("AV:L/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"), SPEC)


def test_exact_score_only_for_unmerged_predictions():
    scores = score_predictions(
        predictions(
            "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
            "AV:L+P/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
            # Both members score 0.0, but the label is still ambiguous.
            "AV:L+P/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:N",
        ),
        SPEC,
    )
    assert list(scores.columns) == ["group_id", "score_min", "score_max", "score_exact"]
    assert scores.score_exact.iloc[0] == 9.8
    assert scores.score_exact.iloc[1:].isna().all()
    assert scores.score_max.iloc[2] == 0.0


def test_true_score_uses_the_original_unmerged_labels():
    row = {**parse("AV:L+P/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H")}
    row |= {f"{m}_raw": v for m, v in parse("AV:P/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H").items()}
    assert true_scores(pd.DataFrame([row])).tolist() == [6.8]


def test_coverage_width_and_exact_summary():
    scores = pd.DataFrame(
        {
            "group_id": list("abcd"),
            "score_min": [9.8, 5.0, 6.8, 6.8],
            "score_max": [9.8, 5.0, 8.4, 8.4],
            "score_exact": [9.8, 5.0, None, None],
        }
    )
    # a: exact hit. b: exact miss by 2.5. c: on the lower edge, covered. d: just above, missed.
    out = summarise_scores(scores, pd.Series([9.8, 7.5, 6.8, 8.5]))
    assert out["coverage"] == 0.5
    assert out["mean_width"] == pytest.approx(0.8)
    assert out["exact_scores"] == {
        "rows": 2, "share": 0.5, "correct": 0.5, "mean_absolute_error": pytest.approx(1.25)
    }
    assert out["merged_ranges"] == {
        "rows": 2, "share": 0.5, "coverage": 0.5, "mean_width": pytest.approx(1.6)
    }


def test_summary_without_any_merged_prediction():
    scores = pd.DataFrame({"group_id": ["a"], "score_min": [5.0], "score_max": [5.0],
                           "score_exact": [5.0]})
    out = summarise_scores(scores, pd.Series([5.0]))
    assert out["merged_ranges"] == {"rows": 0, "share": 0.0, "coverage": None, "mean_width": None}
