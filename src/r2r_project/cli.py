"""Member D: run these commands from an editable Project 3 checkout."""

import argparse
import importlib.metadata as metadata
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

from cvss_neural import METRICS
from cvss_neural.config import ROOT, load_config
from cvss_neural.data import SnapshotError, verify_snapshot

from .contracts import require, validate
from .integration import automatic_plan, integrate
from .neural import EXAMPLE, predict, smoke, staged_run, tracking, workspace

PACKAGES = (
    "numpy",
    "pandas",
    "pyarrow",
    "scipy",
    "scikit-learn",
    "torch",
    "mlflow",
    "optuna",
    "matplotlib",
    "joblib",
)
COMMANDS = {
    "install": "Install this checkout and its development extra",
    "test": "Run the whole pytest suite",
    "validate": "Check data, saved predictions, provenance and owner files",
    "demo": "Present the verified saved experiment without a refit",
    "reproduce": "Replay the frozen handoff and verify a local raw ZIP if present",
    "prepare": "Rebuild from the verified ZIP in a fresh run directory",
    "baseline": "Run Member B's adapter or validate their saved package",
    "train": "Explicit opt-in neural refit, registration and official test pass",
    "tune": "Explicit opt-in validation-only Optuna search",
    "evaluate": "Check saved reports and invoke Member C if installed",
    "predict": "Show a saved example, or use a registered model with --text",
    "mlflow": "Inspect the local tracking database or launch its loopback UI",
    "integration-check": "Check every delivered component, optionally require all",
}


def parser():
    p = argparse.ArgumentParser(prog="python -m r2r_project", description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    for name, description in COMMANDS.items():
        cmd = commands.add_parser(name, help=description, description=description)
        if name in {"prepare", "tune", "train", "mlflow", "predict", "demo"}:
            cmd.add_argument("--run", help="fresh run ID for writers, saved run ID for readers")
        if name == "demo":
            mode = cmd.add_mutually_exclusive_group()
            mode.add_argument(
                "--live", action="store_true", help="predict from trusted local registry"
            )
            mode.add_argument("--smoke", action="store_true", help="one synthetic epoch on CPU")
        if name in {"predict", "demo"}:
            cmd.add_argument("--text", help="advisory for live inference")
        if name in {"prepare", "reproduce"}:
            cmd.add_argument("--snapshot", type=Path, help="path to the archived OSV ZIP")
        if name == "mlflow":
            cmd.add_argument("--serve", action="store_true", help="start UI on 127.0.0.1")
        if name == "integration-check":
            mode = cmd.add_mutually_exclusive_group()
            mode.add_argument(
                "--strict", action="store_true", help="require both team CLIs and outputs"
            )
            mode.add_argument(
                "--auto", action="store_true", help="require strict checks once both CLIs arrive"
            )
        if name == "train":
            cmd.add_argument(
                "--confirm-final", action="store_true", help="permit another test evaluation"
            )
        if name == "tune":
            cmd.add_argument("--trials", type=int, choices=range(1, 21), metavar="1..20")
    commands.add_parser("help", help="Show all project targets")
    return p


def readiness():
    versions = "  ".join(f"{p} {metadata.version(p)}" for p in PACKAGES)
    print(f"Python {sys.version.split()[0]} | {sys.platform} | CPU")
    print(versions)


def describe(bundle):
    manifest, stats = bundle.manifest, bundle.summary
    source = stats["snapshot"]
    print(f"OSV PyPI | frozen {manifest['snapshot_downloaded']} | {manifest['license']}")
    print("Snapshot SHA-256 (recorded):", manifest["snapshot_sha256"])
    print("Dataset SHA-256 (verified):", manifest["dataset_sha256"])
    print(
        f"{source['read']:,} read, {source['rejected']} rejected, {source['withdrawn']} withdrawn,"
        f" {stats['alias']['groups']:,} alias groups, {stats['duplicate_text_dropped']} duplicate texts dropped"
    )
    print(f"{manifest['rows']:,} labelled groups | training-only class map | chronological splits")
    for split in ("train", "val", "test"):
        first, last = stats["split_dates"][split]
        print(f"  {split:<5} {manifest['split_rows'][split]:>5,}   {first} to {last}")
    for metric in METRICS:
        for label, members in bundle.spec[metric]["classes"].items():
            if len(members) > 1:
                print(
                    f"  {metric}={label} can mean {' or '.join(members)}. Preserve the score range."
                )
    print(
        f"Member A: VERIFIED | {len(bundle.predictions)} frozen MLP predictions | "
        f"SHA-256 {bundle.prediction_hash}"
    )


def results(bundle):
    report = bundle.results
    print("SAVED results from artifacts/metrics_test.json | no new test scoring")
    print(f"Optuna: {bundle.best['trials']} trials | best epoch {report['best_epoch']}")
    for track, name in (("model", "MLP"), ("majority_baseline", "Neural-track majority reference")):
        test = report[track]["test"]
        print(
            f"{name}: mean macro-F1 {test['mean_macro_f1']:.4f} | "
            f"exact merged vector {test['exact_vector_match']:.4f}"
        )
    print("Neural MLflow run recorded in handoff:", report["mlflow_run_id"])


def run(args):
    command = args.command
    if command == "help":
        parser().print_help()
        return 0
    if command == "install":
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-e", ".[dev]"], cwd=ROOT, check=True
        )
        return 0
    if command == "test":
        return subprocess.call([sys.executable, "-m", "pytest"], cwd=ROOT)
    if command == "mlflow":
        root = workspace(args.run) if args.run else ROOT
        require(root.is_dir(), f"Run missing: {root}")
        present = tracking(root, load_config(root / "config/neural.toml"), serve=args.serve)
        require(
            not args.serve or present or (root / "mlflow.db").exists(),
            "Run a local experiment first.",
        )
        return 0
    if command in {"prepare", "train", "tune"}:
        validate()
        staged_run(
            command,
            args.run,
            getattr(args, "snapshot", None),
            getattr(args, "trials", None),
            getattr(args, "confirm_final", False),
        )
        return 0

    if command == "demo":
        print("Project 3 | Predicting CVSS v3 metrics from advisory text")
        print("Can OSV PyPI advisory text predict all eight CVSS base metrics?")
        require(
            not (args.text or args.run) or args.live, "Use --live for new text or a registered run"
        )
    readiness()
    bundle = validate()
    describe(bundle)
    if command == "predict":
        require(not args.run or args.text, "Supply --text for a registered run")
        predict(bundle, args.text, args.run)
        return 0
    if command in {"demo", "reproduce", "evaluate"}:
        results(bundle)
    strict = getattr(args, "strict", False)
    target = command if command in {"baseline", "evaluate"} else None
    if getattr(args, "auto", False):
        strict, target = automatic_plan(ROOT, os.environ.get("R2R_BASE_SHA", ""))
        print("Automatic mode:", "STRICT" if strict else "AVAILABLE")
    pending = integrate(ROOT, bundle, strict=strict, target=target)
    if command == "integration-check" and (strict or args.auto):
        print("PENDING TEAM COMPONENTS" if pending else "FULL INTEGRATION PASSED")
    if command == "demo":
        print("Pipeline: scrubbed text -> training-only TF-IDF -> shared MLP -> eight heads.")
        print("MLflow and Optuna records are from the neural track.")
        predict(bundle)
        tracking(ROOT, load_config())
        if args.smoke:
            smoke()
        if args.live:
            predict(bundle, args.text or EXAMPLE, args.run)
    if command in {"reproduce", "demo"}:
        snap = load_config()["snapshot"]
        supplied = getattr(args, "snapshot", None)
        path = supplied or ROOT / snap["path"]
        if path.is_file() or supplied:
            verify_snapshot(path, snap["sha256"])
            print("Frozen ZIP verified:", path)
        else:
            print("Raw rebuild: PENDING - archived ZIP absent. Committed replay is independent.")
    print(
        "Committed handoff: PASS | Integration:",
        "PENDING: " + ", ".join(pending) if pending else "PASS",
    )
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    try:
        return run(args)
    except (
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        ImportError,
        metadata.PackageNotFoundError,
        SnapshotError,
        sqlite3.Error,
        AssertionError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"{args.command} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
