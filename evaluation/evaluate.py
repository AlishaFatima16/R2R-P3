"""Compare three held-out prediction files against one independent reference."""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from cvss_metrics import METRICS, compare


def canonical(package):
    return re.sub(r"[-_.]+", "-", package.strip().lower())


def read_rows(path, truth=False):
    rows = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or "group_id" not in fields:
            raise ValueError(f"{path}: expected unique headers including group_id")
        prefix = "true_" if truth else "pred_"
        keys = {m: prefix + m if prefix + m in fields else m for m in METRICS}
        if set(keys.values()) - set(fields):
            raise ValueError(f"{path}: eight CVSS columns required")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}: malformed CSV at line {reader.line_num}")
            gid = row["group_id"].strip()
            if not gid or gid in rows:
                raise ValueError(f"{path}: missing or repeated ID {gid}")
            if "split" in row and row["split"].strip().lower() != "test":
                raise ValueError(f"{path}: export just the test partition")
            values = {metric: row[key].strip() for metric, key in keys.items()}
            if truth:
                values["packages"] = row.get("packages", row.get("package", "")).strip()
                values["text"] = row.get("text", "").strip() or " ".join(
                    (row.get("summary", ""), row.get("details", ""))).strip()
                if not values["packages"] or not values["text"]:
                    raise ValueError(f"Reference needs affected packages and text for {gid}")
            rows[gid] = values
    return rows


def seed_ids(truth, seeds):
    return {gid for gid, row in truth.items()
            if {canonical(x) for x in re.split(r"[|,;]", row["packages"])} & seeds}


def write_table(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report(truth, models, output, title):
    output.mkdir(parents=True, exist_ok=True)
    result = compare(truth, models)
    for name, rows in result.items():
        write_table(output / (name + ".csv"), rows, list(rows[0]))
    lines = [f"# {title}", "", f"{len(truth)} unique advisory groups.", "",
             "| Model | Mean macro-F1 | Mean balanced accuracy | Exact match |",
             "|---|---:|---:|---:|"]
    for r in result["summary"]:
        lines.append(f"| {r['model']} | {r['mean_macro_f1']:.3f} | "
                     f"{r['mean_balanced_accuracy']:.3f} | {r['exact_vector_match']:.3f} |")
    lines += ["", "## Differences by metric", "",
              "| Metric | Majority F1 | Logistic F1 | Neural F1 | Neural only correct "
              "vs logistic | Logistic only correct vs neural |",
              "|---|---:|---:|---:|---:|---:|"]
    errors = []
    examples = []
    for m in METRICS:
        scores = {r["model"]: r["macro_f1"] for r in result["metrics"] if r["metric"] == m}
        counts = Counter()
        mistakes = Counter()
        cases = {}
        for gid, row in sorted(truth.items()):
            guesses = {name: pred[gid][m] for name, pred in models.items()}
            correct = (guesses["neural"] == row[m], guesses["logistic"] == row[m])
            counts[correct] += 1
            if not correct[0]:
                mistakes[row[m], guesses["neural"]] += 1
            if any(value != row[m] for value in guesses.values()):
                errors.append(dict(group_id=gid, metric=m, actual=row[m], **guesses,
                                   packages=row["packages"], text=row["text"]))
                if not all(correct):
                    cases.setdefault(correct, (gid, row, guesses))
        lines.append(f"| {m} | {scores['majority']:.3f} | {scores['logistic']:.3f} | "
                     f"{scores['neural']:.3f} | {counts[True, False]} | {counts[False, True]} |")
        if mistakes:
            (actual, predicted), n = mistakes.most_common(1)[0]
            examples += [f"### {m}", "",
                         f"Most frequent neural error: {actual} → {predicted} ({n} groups).", ""]
        else:
            examples += [f"### {m}", "", "No neural errors in this slice.", ""]
        for pair, (gid, row, guesses) in cases.items():
            pattern = {(True, False): "Only neural matched among the two learned models",
                       (False, True): "Only logistic matched among the two learned models",
                       (False, False): "Both learned models missed"}[pair]
            excerpt = " ".join(row["text"].split())[:350].rstrip().replace("<", "&lt;")
            examples += [f"- {gid} — {pattern}. Reference {row[m]}, neural "
                         f"{guesses['neural']}, logistic {guesses['logistic']}, "
                         f"majority {guesses['majority']}.", "", f"  > {excerpt}", ""]
    write_table(output / "errors.csv", errors,
                ["group_id", "metric", "actual", *models, "packages", "text"])
    lines += ["", "## Error review", "",
              "The first group by ID illustrates each observed disagreement pattern. "
              "Excerpts may omit context. Counts cover the full slice.", "", *examples,
              "## Interpretation limits", "",
              "Text can omit deployment assumptions, privilege requirements or the affected "
              "security boundary. Sparse classes make individual errors influential. An advisory "
              "may describe several versions, and assessors can disagree. Exact match here "
              "compares all eight mapped labels. Merging labels can hide original differences. "
              "The R2R subset overlaps the full set and reflects package selection bias."]
    (output / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def run(args):
    truth = read_rows(args.truth, truth=True)
    models = {name: read_rows(getattr(args, name)) for name in ("majority", "logistic", "neural")}
    seeds = {canonical(p) for p in args.seeds.read_text(encoding="utf-8-sig").splitlines()
             if p.strip()}
    if not seeds:
        raise ValueError("No R2R seed names")
    ids = seed_ids(truth, seeds)
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Choose a fresh output folder to avoid mixing runs")
    report(truth, models, args.output / "all", "All test groups")
    if ids:
        report({i: truth[i] for i in sorted(ids)},
               {k: {i: rows[i] for i in sorted(ids)} for k, rows in models.items()},
               args.output / "r2r", "R2R seed packages")
    else:
        (args.output / "no_seed_matches.txt").write_text("No seed groups. Metrics undefined.\n")
    print(f"Evaluated {len(truth)} groups including {len(ids)} R2R groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("truth", "majority", "logistic", "neural", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seeds", type=Path, default=Path(__file__).with_name("r2r_seeds.txt"))
    run(parser.parse_args())
