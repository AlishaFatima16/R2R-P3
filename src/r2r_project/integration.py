"""Adapters for the baseline and comparison handoffs. No fitting or scoring here."""

import math
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from cvss_neural import METRICS
from cvss_neural.data import sha256_file

from . import member_c
from .contracts import DATA, read_json, require, validate_predictions

BASELINES = ("majority", "logreg")
NEURAL = Path("artifacts/predictions_mlp_test.parquet")
# The two provisional entry points are deliberately explicit. Never execute a discovered script.
ENTRY = {"baseline": "cvss_baselines", "evaluate": "cvss_evaluation"}
SAVED = {"baseline": "baselines", "evaluate": "evaluation"}


def automatic_plan(root: Path, previous: str = ""):
    """Choose strict integration as soon as both source adapters arrive, in either order."""
    adapters = {key: f"src/{module}/__main__.py" for key, module in ENTRY.items()}
    native = "evaluation/evaluate.py"
    if (root / "evaluation").is_dir():
        adapters["evaluate"] = native
    present = {key for key, name in adapters.items() if (root / name).is_file()}
    if previous and previous != "0" * 40:
        require(re.fullmatch(r"[0-9a-f]{40}", previous), "Invalid comparison commit")
        tracked = subprocess.run(
            [
                "git",
                "ls-tree",
                "-r",
                "--name-only",
                previous,
                "--",
                *sorted({native, *adapters.values()}),
            ],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.splitlines()
        removed = [name for key, name in adapters.items() if key not in present and name in tracked]
        if native in tracked and not (root / native).is_file():
            removed.append(native)
        require(not removed, f"Previously delivered adapter removed: {removed}")
    if present == set(adapters):
        return True, None
    # Validate B's generated outputs even if C has not delivered yet.
    return False, "baseline" if "baseline" in present else None


def unit(value, name):
    require(
        type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1,
        f"Expected a number in [0,1]: {name}",
    )


def check_lineage(report, bundle, files):
    require(report["dataset_sha256"] == bundle.manifest["dataset_sha256"], "Stale dataset hash")
    require(
        report["split"] == "test" and report["rows"] == len(bundle.test_ids),
        "Expected full test coverage",
    )
    require(report["prediction_sha256"] == files, "Stale prediction hash or model set")


def check_scores(scores, frame, spec):
    """Enforce range semantics. CVSS arithmetic stays with Member B."""
    require(
        scores.columns.is_unique and set(scores) == {"group_id", "score_min", "score_max"},
        "Expected group_id, score_min, score_max in range file",
    )
    require(scores.notna().all().all(), "Null score endpoint or ID")
    require(
        scores.group_id.is_unique and set(scores.group_id) == set(frame.group_id),
        "Range IDs do not match predictions",
    )
    require(
        all(
            pd.api.types.is_numeric_dtype(scores[c]) and not pd.api.types.is_bool_dtype(scores[c])
            for c in ("score_min", "score_max")
        ),
        "Expected numeric range endpoints",
    )
    lower, upper = scores.score_min, scores.score_max
    require(
        lower.between(0, 10).all() and upper.between(0, 10).all() and lower.le(upper).all(),
        "Expected finite ordered base-score bounds within [0,10]",
    )
    ambiguous = pd.concat(
        [
            frame[m + "_pred"].map(
                {label: len(members) > 1 for label, members in spec[m]["classes"].items()}
            )
            for m in METRICS
        ],
        axis=1,
    ).any(axis=1)
    widths = scores.set_index("group_id").reindex(frame.group_id)
    point = widths.score_min.eq(widths.score_max).to_numpy()
    require(point[~ambiguous.to_numpy()].all(), "Unmerged vector needs identical endpoints")


def baseline_files(folder, bundle):
    files = {}
    paths = {}
    for name in BASELINES:
        path = folder / f"predictions_{name}_test.parquet"
        frame = pd.read_parquet(path)
        validate_predictions(frame, bundle.test_ids, bundle.spec, name)
        check_scores(pd.read_parquet(folder / f"ranges_{name}_test.parquet"), frame, bundle.spec)
        files[name] = sha256_file(path)
        paths[name] = path
    report = read_json(folder / "baseline.json")
    check_lineage(report, bundle, files)
    require(set(report["models"]) == set(BASELINES), "Missing baseline results")
    for name in BASELINES:
        item = report["models"][name]
        for key in ("mean_macro_f1", "exact_vector_match", "coverage"):
            unit(item[key], f"{name}.{key}")
        width = item["mean_width"]
        require(type(width) in (int, float) and 0 <= width <= 10, f"{name}: invalid range width")
    return report, paths


def comparison_files(folder, bundle, baselines):
    result = read_json(folder / "comparison.json")
    hashes = {"mlp": bundle.prediction_hash, **baselines["prediction_sha256"]}
    check_lineage(result, bundle, hashes)
    require(set(result["models"]) == set(hashes), "Comparison requires mlp, majority and logreg")
    for name, item in result["models"].items():
        unit(item["mean_macro_f1"], name)
        unit(item["exact_vector_match"], name)
        require(set(item["per_metric"]) == set(METRICS), f"{name}: require eight metrics")
        for metric, values in item["per_metric"].items():
            unit(values["macro_f1"], metric)
            unit(values["balanced_accuracy"], metric)
            labels = sorted(bundle.spec[metric]["classes"])
            require(set(values["per_class"]) == set(labels), f"{metric}: wrong class labels")
            for numbers in values["per_class"].values():
                for key in ("precision", "recall", "f1"):
                    unit(numbers[key], key)
            cm = values["confusion_matrix"]
            require(
                cm["labels"] == labels
                and len(cm["matrix"]) == len(labels)
                and all(len(row) == len(labels) for row in cm["matrix"])
                and all(type(n) is int and n >= 0 for row in cm["matrix"] for n in row)
                and sum(map(sum, cm["matrix"])) == len(bundle.test_ids),
                f"{metric}: invalid confusion matrix",
            )
        require(
            math.isclose(
                item["mean_macro_f1"],
                sum(row["macro_f1"] for row in item["per_metric"].values()) / len(METRICS),
                abs_tol=1e-6,
            ),
            f"{name}: inconsistent mean across eight reports",
        )
        source = bundle.results["model"]["test"] if name == "mlp" else baselines["models"][name]
        for key in ("mean_macro_f1", "exact_vector_match"):
            require(
                math.isclose(source[key], item[key], abs_tol=1e-6),
                f"{name}: comparison differs from saved {key}",
            )
    seed = result["r2r_seed"]
    require(
        type(seed["rows"]) is int
        and 0 < seed["rows"] <= len(bundle.test_ids)
        and set(seed["mean_macro_f1"]) == set(hashes)
        and seed["source"].strip(),
        "C: expected a documented, separate R2R seed cohort",
    )
    for value in seed["mean_macro_f1"].values():
        unit(value, "R2R mean macro-F1")
    require(
        (folder / "errors.md").read_text(encoding="utf-8").strip(), "Empty qualitative analysis"
    )
    return result


def invoke(root, action, arguments):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")
    cmd = [sys.executable, "-m", ENTRY[action], *map(str, arguments)]
    subprocess.run(cmd, cwd=root, env=env, check=True, timeout=900)


def integrate(root: Path, bundle, *, strict=False, target=None):
    """Validate saved work or stage the owners' commands once in dependency order."""
    author = {"baseline": "B", "evaluate": "C"}
    pending = []
    ready = {}
    paths = {}
    for action, module in ENTRY.items():
        if action == "evaluate" and (root / "evaluation").exists():
            seeds = member_c.reference(root, bundle)
            if "baseline" in ready:
                member_c.compare_team(root, bundle, seeds, paths, ready["baseline"])
            else:
                print("Member C: team comparison awaits Member B predictions")
            continue
        letter = author[action]
        code = root / "src" / module
        folder = root / "outputs" / SAVED[action]
        present = code.exists()
        # An owner using another convention needs an explicit adapter, never a silent skip.
        if not present:
            alternatives = (
                ("*baseline*", "*logreg*") if action == "baseline" else ("*evaluat*", "*compar*")
            )
            others = {
                p.name
                for pattern in alternatives
                for p in (root / "src").glob(pattern)
                if p.is_dir() or p.suffix == ".py"
            }
            require(
                not others,
                f"Unmapped Member {letter} source {sorted(others)}. Update ENTRY for {module}.",
            )
        require(
            folder.resolve().is_relative_to(root.resolve() / "outputs"),
            f"{folder} escapes project outputs",
        )
        if present:
            require((code / "__main__.py").is_file(), f"{code}: add __main__.py or update adapter")
            invoke(root, action, ["--help"])
        must_run = target == action or (strict and present and not folder.exists())
        if not present and not folder.exists():
            pending.append(f"{letter} ({module})")
            print(f"Member {letter}: PENDING - expected src/{module} or {folder.relative_to(root)}")
            if target == action:
                raise ValueError(f"Member {letter} entry point missing: {module}")
            continue
        if not present and target == action:
            print(f"Member {letter}: replaying saved files. CLI pending.")
        if action == "evaluate" and "baseline" not in ready:
            require(
                not folder.exists(), "C comparison present without verified Member B predictions"
            )
            if target == "evaluate":
                raise ValueError("Run baseline after Member B supplies its handoff")
            print("Member C: PENDING - needs verified Member B predictions")
            pending.append("C (needs B)")
            continue
        if must_run and present and not folder.exists():
            folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(
            prefix=".handoff-", dir=folder.parent if folder.parent.exists() else None
        ) as tmp:
            if must_run and present and not folder.exists():
                args = ["--data-dir", root / DATA, "--output-dir", Path(tmp) / "result"]
                if action == "evaluate":
                    args.extend(
                        [
                            "--mlp",
                            root / NEURAL,
                            "--majority",
                            paths["majority"],
                            "--logreg",
                            paths["logreg"],
                        ]
                    )
                invoke(root, action, args)
                current = Path(tmp) / "result"
            else:
                current = folder
            require(not current.is_symlink(), f"Expected a real output directory: {current}")
            if must_run and present:
                require(current.is_dir(), f"{action} produced no result directory")
            if not current.is_dir():
                pending.append(f"{letter} outputs")
                print(f"Member {letter}: PENDING - run python -m r2r_project {action}")
                continue
            if action == "baseline":
                report, paths = baseline_files(current, bundle)
            else:
                report = comparison_files(current, bundle, ready["baseline"])
            if current != folder:
                folder.parent.mkdir(exist_ok=True, parents=True)
                # Same-volume atomic publication. Never overwrite saved owner files.
                current.rename(folder)
                if action == "baseline":
                    paths = {name: folder / path.name for name, path in paths.items()}
            ready[action] = report
            print(f"Member {letter}: VERIFIED saved handoff ({folder.relative_to(root)})")
            for name, entry in report["models"].items():
                print(
                    f"  {name}: reported mean macro-F1 {entry['mean_macro_f1']:.4f}, "
                    f"exact vector {entry['exact_vector_match']:.4f}"
                )
            if not present:
                pending.append(f"{letter} entry point")
                print(f"Member {letter}: PENDING source - provide src/{module}/__main__.py")
    if strict and pending:
        raise ValueError(
            "Strict integration needs " + ", ".join(pending) + ". See README handoffs."
        )
    return pending
