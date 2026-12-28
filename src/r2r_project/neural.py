import os
import re
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd

from cvss_neural import METRICS
from cvss_neural.config import ROOT, load_config
from cvss_neural.data import sha256_file, verify_snapshot

from .contracts import DATA, FILES, read_json, require

EXAMPLE = "An advisory describes incorrect handling of a malformed project file."
RUNS = ROOT / "outputs" / "member_d"


def workspace(name: str | None) -> Path:
    require(
        name and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", name),
        "Supply --run NAME using letters, digits, underscore or hyphen",
    )
    path = RUNS / name
    require(
        path.resolve().is_relative_to(ROOT.resolve() / "outputs" / "member_d")
        and path.resolve().parent == RUNS.resolve(),
        "Invalid run location",
    )
    return path


def neural(work, *args):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(work / "src")
    env["MLFLOW_DISABLE_TELEMETRY"] = "true"
    for key in ("MLFLOW_RUN_ID", "MLFLOW_TRACKING_URI", "MLFLOW_REGISTRY_URI"):
        env.pop(key, None)
    subprocess.run([sys.executable, "-m", "cvss_neural", *args], env=env, cwd=work, check=True)


def staged_run(action, name, snapshot=None, trials=None, confirm=False):
    """Run the unchanged, file-relative neural CLI in a private copy of its inputs."""
    cfg = load_config()
    work = workspace(name)
    require(action in ("prepare", "tune", "train"), "Unknown neural stage")
    require(not work.exists(), f"{work} exists. Choose a new run name to preserve this run.")
    if action == "prepare":
        source = Path(snapshot or ROOT / cfg["snapshot"]["path"]).resolve()
        pinned = read_json(ROOT / DATA / "MANIFEST.json")
        require(cfg["snapshot"]["sha256"] == pinned["snapshot_sha256"], "Unpinned snapshot config")
        verify_snapshot(source, cfg["snapshot"]["sha256"])
    elif action == "train":
        require(
            confirm,
            "Final training opens the test split. Pass --confirm-final for an authorised rerun.",
        )
    RUNS.mkdir(exist_ok=True, parents=True)
    work.mkdir()
    package = ROOT / "src" / "cvss_neural"
    shutil.copytree(
        package, work / "src" / package.name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    (work / "config").mkdir()
    shutil.copy2(ROOT / "config/neural.toml", work / "config/neural.toml")
    if action == "prepare":
        dest = work / cfg["snapshot"]["path"]
        require(
            dest.resolve().is_relative_to(work.resolve()), "Snapshot path escapes run directory"
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        neural(work, "prepare")
        pinned = read_json(ROOT / DATA / "MANIFEST.json")
        rebuilt = read_json(work / DATA / "MANIFEST.json")
        require(rebuilt["snapshot_sha256"] == pinned["snapshot_sha256"], "Rebuilt snapshot differs")
        require(
            sha256_file(work / DATA / rebuilt["dataset"]) == rebuilt["dataset_sha256"],
            "Rebuilt dataset failed checksum validation",
        )
        expected = pd.read_parquet(ROOT / DATA / pinned["dataset"])
        actual = pd.read_parquet(work / DATA / rebuilt["dataset"])
        pd.testing.assert_frame_equal(expected, actual, check_exact=True)
        for filename in FILES[1:]:
            require(
                read_json(ROOT / DATA / filename) == read_json(work / DATA / filename),
                f"Rebuild changed {filename}",
            )
        matched = rebuilt["dataset_sha256"] == pinned["dataset_sha256"]
        print("Rebuilt tables match. Byte-identical Parquet:", matched)
    else:
        shutil.copytree(ROOT / DATA, work / DATA)
        if action == "tune":
            neural(work, "tune", *(["--trials", str(trials)] if trials else []))
        else:
            out = work / "artifacts"
            out.mkdir()
            shutil.copy2(ROOT / "artifacts/best_params.json", out)
            neural(work, "final")
    print("Isolated rerun:", work)


def tracking(root: Path, cfg: dict, *, serve=False):
    """Inspect SQLite read-only. Avoid creating an empty tracking store during a demo."""
    uri = cfg["mlflow"]["tracking_uri"]
    require(uri.startswith("sqlite:///"), "Adapter expects the team's local SQLite URI")
    db = (root / uri.removeprefix("sqlite:///")).resolve()
    require(db.is_relative_to(root.resolve()), "Expected local MLflow storage")
    if not db.is_file():
        print(f"MLflow: no local store at {db}. Saved JSON and predictions are available.")
        return False

    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as con:
        rows = con.execute(
            "SELECT COUNT(*) FROM runs r JOIN experiments e ON r.experiment_id=e.experiment_id "
            "WHERE e.name=? AND r.lifecycle_stage='active'",
            (cfg["mlflow"]["experiment"],),
        ).fetchone()[0]
        versions = con.execute(
            "SELECT COUNT(*) FROM model_versions WHERE name=? AND status='READY'",
            (cfg["mlflow"]["registered_model"],),
        ).fetchone()[0]
    print(f"MLflow: {rows} local experiment runs, {versions} ready registered versions.")
    if serve:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "mlflow",
                "ui",
                "--backend-store-uri",
                "sqlite:///" + db.as_posix(),
                "--host",
                "127.0.0.1",
            ],
            cwd=root,
            check=True,
        )
    return bool(versions)


def display_sample(bundle):
    row = bundle.predictions.sort_values("group_id").iloc[0]
    print("Saved MLP prediction |", row.group_id, "| test")
    for metric in METRICS:
        label = row[metric + "_pred"]
        probability = row[metric + "_prob_" + label]
        print(f"  {metric:>2} = {label:<5}  saved probability {probability:.3f}")
    print("Merged labels retain all members. No numeric severity is inferred here.")


def predict(bundle, text=None, name=None):
    if text is None:
        display_sample(bundle)
        return
    require(text.strip(), "Supply nonempty advisory text")
    root = workspace(name) if name else ROOT
    require(root.is_dir(), f"Missing run: {root}")
    cfg = load_config(root / "config/neural.toml")
    require(
        tracking(root, cfg), "Live inference requires a trusted, locally registered final model"
    )
    print("Live registered neural prediction", flush=True)
    neural(root, "predict", "--", text)


def smoke():
    """Exercise the team's feature and training utilities with a tiny, synthetic input."""
    import torch

    from cvss_neural.features import encode_labels, fit_vectorizer
    from cvss_neural.train import evaluate, fit

    print("SYNTHETIC CPU SMOKE. No research metrics or saved weights.")
    torch.set_num_threads(1)
    cfg = load_config()
    labels = read_json(ROOT / DATA / "label_spec.json")
    classes = {m: sorted(labels[m]["classes"]) for m in METRICS}
    text = pd.Series(["sample alpha", "example beta", "example gamma", "sample delta"] * 3)
    toy = pd.DataFrame(
        {m: [values[i % len(values)] for i in range(len(text))] for m, values in classes.items()}
    )
    vec = fit_vectorizer(text[:8], 64, 1, 1)
    params = dict(cfg["defaults"], hidden=8)
    result = fit(
        params,
        vec.transform(text[:8]),
        encode_labels(toy.iloc[:8], classes),
        vec.transform(text[8:]),
        encode_labels(toy.iloc[8:], classes),
        classes,
        dict(cfg["train"], max_epochs=1),
    )
    probs = evaluate(result.model, vec.transform([EXAMPLE]))
    require(all(probs[m].shape == (1, len(classes[m])) for m in METRICS), "Unexpected output heads")
    print("Synthetic heads:", " ".join(f"{m}={classes[m][probs[m][0].argmax()]}" for m in METRICS))
