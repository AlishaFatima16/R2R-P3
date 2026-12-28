"""The web page must give the same answers as the Python models. Runs the page's code in Node."""

import csv
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from cvss_baselines.ranges import score_range
from cvss_neural import METRICS

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")

RUNNER = """
const fs = require('fs');
require(process.argv[1] + '/app/model.js');
const Cvss = require(process.argv[1] + '/app/predict.js');
const job = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = {
  scores: (job.vectors || []).map(v => Cvss.scoreRange(v)),
  texts: (job.texts || []).map(t => {
    const r = Cvss.predict(t);
    return {mlp: r.mlp, logreg: r.logreg};
  }),
  words: (job.explain || []).map(([t, m]) => Cvss.explain(t, m)),
};
process.stdout.write(JSON.stringify(out));
"""


def run_page(**job) -> dict:
    done = subprocess.run(
        ["node", "-e", RUNNER, str(ROOT)], input=json.dumps(job), capture_output=True,
        text=True, encoding="utf-8", timeout=600,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.fixture(scope="module")
def test_split():
    data = pd.read_parquet(ROOT / "data/processed/cvss_v1.parquet")
    return data[data["split"] == "test"].set_index("group_id")


@pytest.fixture(scope="module")
def page(test_split):
    return run_page(texts=test_split["text"].tolist())["texts"]


@pytest.mark.parametrize(
    "model, saved",
    [
        ("mlp", "artifacts/predictions_mlp_test.parquet"),
        ("logreg", "outputs/baselines/predictions_logreg_test.parquet"),
    ],
)
def test_page_predicts_the_saved_labels(page, test_split, model, saved):
    expected = pd.read_parquet(ROOT / saved).set_index("group_id").loc[test_split.index]
    shown = pd.DataFrame([{m: r[model][m]["label"] for m in METRICS} for r in page])
    wrong = sum((shown[m].to_numpy() != expected[f"{m}_pred"].to_numpy()).sum() for m in METRICS)
    # The weights are rounded to 8 bits to keep the page small; that may flip a near tie.
    assert wrong <= 0.002 * shown.size, f"{wrong} of {shown.size} labels differ"


def test_page_scores_every_vector_like_python():
    spec = json.loads((ROOT / "data/processed/label_spec.json").read_text(encoding="utf-8"))
    vectors = []
    with open(ROOT / "tests/data/cvss31_all_vectors.csv", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            vector = dict(part.split(":") for part in row["vector"].split("/") if "CVSS" not in part)
            if vector["AV"] in "LP":
                vector["AV"] = "L+P"
            vectors.append(vector)
    expected = [list(score_range(v, spec)) for v in vectors]
    assert run_page(vectors=vectors)["scores"] == expected


def test_highlighted_words_come_from_the_text():
    text = "A remote attacker can send a crafted request over the network."
    [words] = run_page(explain=[[text, "AV"]])["words"]
    assert words and all(text[w["start"]:w["end"]].isalnum() for w in words)
    assert max(w["weight"] for w in words) > 0


def test_empty_text_gives_no_prediction():
    # Without a known word both models would only repeat their most usual answer.
    assert run_page(texts=["", "zzqx qqzx"])["texts"] == [{"mlp": None, "logreg": None}] * 2
