"""CVSS 3.1 base scores against FIRST, who publish the standard.

* cvss31_first_examples.csv: the 28 worked examples in FIRST's CVSS v3.1 Examples document.
* cvss31_all_vectors.csv: all 2,592 base vectors, scored with FIRST's own calculator.
"""

from pathlib import Path

import pandas as pd
import pytest

from cvss_baselines.scoring import base_score, roundup

DATA = Path(__file__).parent / "data"


def parse(vector):
    return dict(part.split(":") for part in vector.split("/"))


@pytest.mark.parametrize(
    "row",
    pd.read_csv(DATA / "cvss31_first_examples.csv").itertuples(),
    ids=lambda row: row.cve,
)
def test_published_first_examples(row):
    assert base_score(parse(row.vector)) == row.base_score


def test_every_possible_vector_matches_the_first_calculator():
    official = pd.read_csv(DATA / "cvss31_all_vectors.csv")
    assert len(official) == official.vector.nunique() == 4 * 2 * 3 * 2 * 2 * 3**3
    ours = official.vector.map(lambda v: base_score(parse(v)))
    assert official[ours != official.base_score].empty


@pytest.mark.parametrize("value, expected", [(4.02, 4.1), (4.0, 4.0), (4.000001, 4.0), (0.0, 0.0)])
def test_roundup_follows_the_specification(value, expected):
    # 4.02 and 4.00 are the specification's own examples. The third is floating-point noise.
    assert roundup(value) == expected


def test_no_impact_scores_zero():
    assert base_score(parse("AV:N/AC:L/PR:N/UI:N/S:C/C:N/I:N/A:N")) == 0.0


def test_a_merged_label_has_no_single_score():
    with pytest.raises(ValueError, match=r"^AV: .*L\+P"):
        base_score({**parse("AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"), "AV": "L+P"})


def test_a_missing_metric_is_an_error():
    vector = parse("AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H")
    del vector["S"]
    with pytest.raises(ValueError, match="^S: "):
        base_score(vector)
