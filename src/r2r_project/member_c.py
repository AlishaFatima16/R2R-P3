"""Use the evaluator and the frozen R2R membership published in PR #1."""

import hashlib
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from cvss_neural import METRICS
from .contracts import require

# Frozen alongside the December dataset. Only line endings vary between platforms.
SEEDS_SHA256 = "cbe8bb240362d4f4d99ab1b1a73f9e48307a847dcc74e1f465760592deecdf0c"
NAMES = {"majority": "majority", "logistic": "logreg", "neural": "mlp"}


def reference(root, bundle):
    """Check Member C's own reference results independently of B's pending outputs."""
    folder = root / "evaluation"
    for name in ("evaluate.py", "benchmark.py", "cvss_metrics.py", "r2r_seeds.txt"):
        require((folder / name).is_file(), f"Incomplete Member C delivery: {name}")
    source = folder / "reports" / "seed_matches.csv"
    digest = hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    require(digest == SEEDS_SHA256, "Member C seed membership changed. Review its provenance.")
    seeds = pd.read_csv(source, keep_default_na=False).set_index("group_id").packages
    require(seeds.index.is_unique and set(seeds.index) <= bundle.test_ids, "Unexpected seed IDs")
    declared = set((folder / "r2r_seeds.txt").read_text(encoding="utf-8").splitlines())
    require(all(set(names.split("|")) <= declared for names in seeds), "Unknown R2R package")
    for scope, count in (("all", len(bundle.test_ids)), ("r2r", len(seeds))):
        base = folder / "reports" / scope
        rows = pd.read_csv(base / "summary.csv").set_index("model")
        require(
            rows.index.is_unique and set(rows.index) == set(NAMES) and rows.groups.eq(count).all(),
            f"Incorrect {scope} comparison coverage",
        )
        require((base / "analysis.md").read_text(encoding="utf-8").strip(), "Missing C analysis")
        for filename in ("metrics", "per_class", "confusion"):
            frame = pd.read_csv(base / (filename + ".csv"))
            groups = frame.groupby(["model", "metric"])
            require(
                set(groups.groups) == {(n, m) for n in NAMES for m in METRICS},
                f"Incomplete {scope} {filename}",
            )
            if filename == "confusion":
                require(groups["count"].sum().eq(count).all(), f"Wrong {scope} matrix sizes")
        if scope == "all":
            for field in ("mean_macro_f1", "exact_vector_match"):
                require(
                    math.isclose(
                        rows.loc["neural", field],
                        bundle.results["model"]["test"][field],
                        abs_tol=1e-6,
                    ),
                    f"Member C neural {field} mismatch",
                )
    print(
        f"Member C: VERIFIED reference reports, {len(bundle.test_ids)} test groups, {len(seeds)} R2R groups"
    )
    return seeds


def compare_team(root, bundle, seeds, paths, baseline):
    """Run C's report function on the submitted predictions, never on stand-ins."""
    # Member C uses sibling imports. Check the origin before running the evaluator.
    location = (root / "evaluation").resolve()
    sys.path.insert(0, str(location))
    try:
        import evaluate
        import cvss_metrics
    finally:
        sys.path.pop(0)
    for module in (evaluate, cvss_metrics):
        require(Path(module.__file__).resolve().parent == location, "Unexpected evaluator origin")
    test = bundle.frame.loc[bundle.frame.split == "test"].set_index("group_id")
    truth = test[[*METRICS, "text"]].copy()
    truth["packages"] = seeds.reindex(test.index, fill_value="")
    models = {}
    for name, key in NAMES.items():
        frame = bundle.predictions if key == "mlp" else pd.read_parquet(paths[key])
        selected = frame.set_index("group_id").loc[test.index, [m + "_pred" for m in METRICS]]
        selected.columns = list(METRICS)
        models[name] = selected
    with TemporaryDirectory(prefix="p3-comparison-") as tmp:
        for scope, ids in (("all", test.index), ("r2r", seeds.index)):
            destination = Path(tmp) / scope
            results = evaluate.report(
                truth.loc[ids].to_dict("index"),
                {k: v.loc[ids].to_dict("index") for k, v in models.items()},
                destination,
                f"Team comparison ({scope})",
            )
            require((destination / "analysis.md").stat().st_size > 0, "Missing analysis")
            require((destination / "errors.csv").is_file(), "Missing error table")
            for row in results["summary"]:
                key = NAMES[row["model"]]
                require(row["groups"] == len(ids), "Wrong evaluation coverage")
                if scope == "all":
                    expected = (
                        bundle.results["model"]["test"] if key == "mlp" else baseline["models"][key]
                    )
                    for field in ("mean_macro_f1", "exact_vector_match"):
                        require(
                            math.isclose(row[field], expected[field], abs_tol=1e-6),
                            f"Member C comparison disagrees with {key} {field}",
                        )
                print(
                    f"  {key}: {scope}, {len(ids)} groups, mean macro-F1 {row['mean_macro_f1']:.4f}, "
                    f"exact vector {row['exact_vector_match']:.4f}"
                )
    print("Member C: VERIFIED live comparison on submitted predictions")
