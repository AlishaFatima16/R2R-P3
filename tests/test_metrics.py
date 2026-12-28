import pandas as pd

from cvss_neural import METRICS
from cvss_neural.metrics import majority_predictions, metric_report, summarise


def test_metric_report_by_hand():
    r = metric_report(["N", "N", "L", "L"], ["N", "L", "L", "L"], ["L", "N"])
    assert r["accuracy"] == 0.75 and r["per_class"]["N"]["recall"] == 0.5
    assert r["confusion_matrix"]["matrix"] == [[2, 0], [1, 1]]


def test_majority_baseline_and_exact_match():
    train = pd.DataFrame({m: ["N", "N", "L"] for m in METRICS})
    truth = pd.DataFrame({m: ["N", "L"] for m in METRICS})
    pred = majority_predictions(train, 2)
    s = summarise(truth, pred, {m: ["L", "N"] for m in METRICS})
    assert (pred["AV"] == "N").all() and s["exact_vector_match"] == 0.5
    assert abs(s["mean_macro_f1"] - 1 / 3) < 1e-9          # (1 + 0) / 2 classes ... = 0.333
