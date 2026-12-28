"""Evaluate aligned CVSS v3 vectors using the team's mapped labels."""
from collections import Counter
from statistics import mean

METRICS = ("AV", "AC", "PR", "UI", "S", "C", "I", "A")


def compare(truth, predictions):
    """Each input maps group IDs to dictionaries keyed by CVSS metric.

    Use a common class set across models within a slice. Balanced accuracy
    averages recall only over labels with true examples in that slice.
    """
    if not truth or not predictions:
        raise ValueError("Both truth and predictions are required")
    for name, rows in [("truth", truth), *predictions.items()]:
        if rows.keys() != truth.keys():
            raise ValueError(f"{name}: group IDs differ from the reference set")
        for group, row in rows.items():
            for metric in METRICS:
                value = row.get(metric)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{name}: missing {metric} for {group}")

    summary, scores, classes, matrices = [], [], [], []
    for model, rows in predictions.items():
        exact = sum(all(rows[g][m] == truth[g][m] for m in METRICS) for g in truth)
        model_scores = []
        for metric in METRICS:
            labels = sorted({r[metric] for data in [truth, *predictions.values()]
                             for r in data.values()})
            counts = Counter((truth[g][metric], rows[g][metric]) for g in truth)
            f1s, recalls = [], []
            for label in labels:
                tp = counts[label, label]
                support = sum(counts[label, x] for x in labels)
                predicted = sum(counts[x, label] for x in labels)
                precision = tp / predicted if predicted else 0.0
                recall = tp / support if support else None
                if support:
                    recalls.append(recall)
                f1 = 2 * tp / (support + predicted) if support + predicted else 0.0
                f1s.append(f1)
                classes.append(dict(model=model, metric=metric, label=label,
                                    support=support, predicted=predicted,
                                    precision=precision, recall=recall, f1=f1))
                for x in labels:
                    matrices.append(dict(model=model, metric=metric, actual=label,
                                         predicted=x, count=counts[label, x]))
            result = dict(model=model, metric=metric, macro_f1=mean(f1s),
                          balanced_accuracy=mean(recalls))
            scores.append(result)
            model_scores.append(result)
        summary.append(dict(model=model, groups=len(truth), exact_matches=exact,
                            exact_vector_match=exact / len(truth),
                            mean_macro_f1=mean(s["macro_f1"] for s in model_scores),
                            mean_balanced_accuracy=mean(
                                s["balanced_accuracy"] for s in model_scores)))
    return dict(summary=summary, metrics=scores, per_class=classes, confusion=matrices)
