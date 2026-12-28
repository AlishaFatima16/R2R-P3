"""Regression checks on the team's frozen test set."""
import unittest

from benchmark import ROOT, METRICS, load_data, read_baseline
from cvss_metrics import compare


class TestBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train, test, mlp = load_data()
        cls.truth = test[list(METRICS)].to_dict("index")
        cls.models = {"neural": mlp.to_dict("index")}
        majority = {m: train[m].mode().iloc[0] for m in METRICS}
        cls.models["majority"] = dict.fromkeys(test.index, majority)
        cls.results = compare(cls.truth, cls.models)

    def test_reference_scores(self):
        neural, majority = self.results["summary"]
        self.assertEqual(neural["groups"], 924)
        self.assertEqual(neural["exact_matches"], 161)
        self.assertAlmostEqual(neural["mean_macro_f1"], 0.619292478)
        self.assertAlmostEqual(majority["mean_macro_f1"], 0.309639477)

    def test_matrix_totals(self):
        for model in self.models:
            for m in METRICS:
                self.assertEqual(sum(r["count"] for r in self.results["confusion"]
                                     if r["model"] == model and r["metric"] == m), 924)

    def test_prediction_schema(self):
        path = ROOT / "artifacts/predictions_mlp_test.parquet"
        self.assertEqual(read_baseline(path), self.models["neural"])
