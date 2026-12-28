"""Compare the frozen MLP with training-only reference baselines."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from evaluate import METRICS, canonical, report, read_rows

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def package_lookup(export):
    seeds = set((HERE / "r2r_seeds.txt").read_text().splitlines())
    matches = defaultdict(set)
    seen = set()
    for path in sorted((export / "packages").glob("*.json")):
        name = canonical(path.stem)
        if name not in seeds:
            continue
        data = json.loads(path.read_bytes())
        if data["is_sample"]:
            raise ValueError("Full R2R export required")
        seen.add(name)
        for record in data["advisories"]:
            for key in [record["id"], *(record.get("ids") or []), *(record.get("aliases") or [])]:
                matches[key].add(name)
    if seen != seeds:
        raise ValueError(f"Missing R2R packages: {sorted(seeds - seen)}")
    return matches


def load_data():
    data = ROOT / "data/processed"
    source = data / "cvss_v1.parquet"
    manifest = json.loads((data / "MANIFEST.json").read_bytes())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    trained = json.loads((ROOT / "artifacts/metrics_test.json").read_bytes())
    if digest != manifest["dataset_sha256"] or digest != trained["dataset"]["dataset_sha256"]:
        raise ValueError("Dataset differs from the neural run")
    frame = pd.read_parquet(source).set_index("group_id", verify_integrity=True)
    train, test = (frame[frame.split == split] for split in ("train", "test"))
    mlp = pd.read_parquet(ROOT / "artifacts/predictions_mlp_test.parquet")
    mlp = mlp.set_index("group_id", verify_integrity=True)
    if not mlp.split.eq("test").all() or set(mlp.index) != set(test.index):
        raise ValueError("Neural predictions must cover exactly the test groups")
    neural = mlp.loc[test.index, [m + "_pred" for m in METRICS]].copy()
    neural.columns = list(METRICS)
    return train, test, neural


@threadpool_limits.wrap(limits=1)
def baselines(train, test):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000,
                                 sublinear_tf=True, strip_accents="unicode")
    x = vectorizer.fit_transform(train.text)
    held_out = vectorizer.transform(test.text)
    majority, logistic = pd.DataFrame(index=test.index), pd.DataFrame(index=test.index)
    for metric in METRICS:
        majority[metric] = train[metric].mode().iloc[0]
        model = LogisticRegression(class_weight="balanced", max_iter=1000, C=1.0)
        logistic[metric] = model.fit(x, train[metric]).predict(held_out)
    return majority.to_dict("index"), logistic.to_dict("index")


def read_baseline(path):
    if path.suffix != ".parquet":
        return read_rows(path)
    frame = pd.read_parquet(path).set_index("group_id", verify_integrity=True)
    if not frame.split.eq("test").all():
        raise ValueError("Expected only test predictions")
    frame = frame[[m + "_pred" for m in METRICS]].copy()
    frame.columns = list(METRICS)
    return frame.to_dict("index")


def run(export, output, supplied=None):
    train, test, neural = load_data()
    packages = package_lookup(export)
    truth = test[[*METRICS, "text"]].to_dict("index")
    for gid, ids in test.record_ids.items():
        names = {name for key in [gid, *ids.split(",")] for name in packages.get(key.strip(), ())}
        truth[gid]["packages"] = "|".join(sorted(names))
    if supplied:
        majority, logistic = map(read_baseline, supplied)
    else:
        majority, logistic = baselines(train, test)
    models = dict(majority=majority, logistic=logistic, neural=neural.to_dict("index"))
    for name, rows in models.items():
        for m in METRICS:
            if not {row[m] for row in rows.values()} <= set(train[m]):
                raise ValueError(f"{name}: unmapped {m} label")
    ids = [gid for gid, row in truth.items() if row["packages"]]
    if not ids:
        raise ValueError("No R2R matches. Check export version and advisory IDs.")
    report(truth, models, output / "all", "All test groups")
    report({i: truth[i] for i in ids},
           {k: {i: rows[i] for i in ids} for k, rows in models.items()},
           output / "r2r", "Test groups linked to R2R seeds")
    pd.Series({i: truth[i]["packages"] for i in ids}, name="packages").to_csv(
        output / "seed_matches.csv", index_label="group_id")
    print(f"{len(train)} training groups, {len(test)} test groups, {len(ids)} seed matches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=ROOT.parent / "R2R-P2/data/r2r_export")
    parser.add_argument("--output", type=Path, default=HERE / "reports")
    parser.add_argument("--baselines", type=Path, nargs=2, metavar=("MAJORITY", "LOGISTIC"))
    args = parser.parse_args()
    run(args.export, args.output, args.baselines)
