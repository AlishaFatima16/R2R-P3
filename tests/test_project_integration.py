"""Artificial handoffs exercise adapters without fitting baselines or reporting study results."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from cvss_neural import METRICS
from cvss_neural.data import sha256_file
from r2r_project import integration


@pytest.fixture
def team(tmp_path):
    toy = SimpleNamespace(
        test_ids={"synthetic-1", "synthetic-2"},
        manifest={"dataset_sha256": "a" * 64},
        spec={m: {"classes": {"H": ["H"], "L": ["L"]}} for m in METRICS},
        results={"model": {"test": {"mean_macro_f1": 0.5, "exact_vector_match": 0.5}}},
        prediction_hash="b" * 64,
    )
    for name in integration.ENTRY.values():
        code = tmp_path / "src" / name
        code.mkdir(parents=True)
        (code / "__init__.py").write_text("")
        (code / "__main__.py").write_text("import argparse\nargparse.ArgumentParser().parse_args()")
    return tmp_path, toy


def fake_baselines(folder, bundle):
    folder.mkdir(parents=True)
    files = {}
    for name in integration.BASELINES:
        pred = pd.DataFrame(
            {
                "group_id": sorted(bundle.test_ids),
                "split": "test",
                "model_name": name,
                **{m + "_pred": ["H", "L"] for m in METRICS},
            }
        )
        path = folder / f"predictions_{name}_test.parquet"
        pred.to_parquet(path, index=False)
        pd.DataFrame(
            dict(group_id=pred.group_id, score_min=[1.0, 3.0], score_max=[1.0, 3.0])
        ).to_parquet(folder / f"ranges_{name}_test.parquet", index=False)
        files[name] = sha256_file(path)
    report = dict(
        dataset_sha256=bundle.manifest["dataset_sha256"],
        split="test",
        rows=2,
        prediction_sha256=files,
        models={
            name: dict(mean_macro_f1=0.5, exact_vector_match=0.5, coverage=1.0, mean_width=0.0)
            for name in files
        },
    )
    (folder / "baseline.json").write_text(json.dumps(report))
    return report


def fake_comparison(folder, bundle, b):
    folder.mkdir(parents=True)
    hashes = {"mlp": bundle.prediction_hash, **b["prediction_sha256"]}
    cell = dict(
        macro_f1=0.5,
        balanced_accuracy=0.5,
        per_class={k: dict(precision=0.5, recall=0.5, f1=0.5) for k in ("H", "L")},
        confusion_matrix=dict(labels=["H", "L"], matrix=[[1, 0], [1, 0]]),
    )
    models = {
        name: dict(
            mean_macro_f1=0.5, exact_vector_match=0.5, per_metric=dict.fromkeys(METRICS, cell)
        )
        for name in hashes
    }
    seed = dict(source="isolated fixture", rows=1, mean_macro_f1=dict.fromkeys(hashes, 0.5))
    report = dict(
        dataset_sha256=bundle.manifest["dataset_sha256"],
        split="test",
        rows=2,
        prediction_sha256=hashes,
        models=models,
        r2r_seed=seed,
    )
    (folder / "comparison.json").write_text(json.dumps(report))
    (folder / "errors.md").write_text("Synthetic schema fixture only.")
    return report


def test_absent_or_unusable_component(tmp_path, capsys):
    assert len(integration.integrate(tmp_path, None)) == 2
    assert capsys.readouterr().out.count("PENDING") == 2
    with pytest.raises(ValueError, match="Strict"):
        integration.integrate(tmp_path, None, strict=True)
    (tmp_path / "src" / integration.ENTRY["baseline"]).mkdir(parents=True)
    with pytest.raises(ValueError, match="__main__"):
        integration.integrate(tmp_path, None)


def test_partial_files_fail_available_mode(tmp_path):
    (tmp_path / "outputs" / "baselines").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        integration.integrate(tmp_path, None)


def test_bad_entry_point_fails_even_when_cli_optional(team):
    import subprocess

    root, bundle = team
    script = root / "src" / integration.ENTRY["baseline"] / "__main__.py"
    script.write_text("raise SystemExit(17)")
    with pytest.raises(subprocess.CalledProcessError):
        integration.integrate(root, bundle)


def test_strict_with_valid_saved_handoffs(team):
    root, bundle = team
    b = fake_baselines(root / "outputs/baselines", bundle)
    fake_comparison(root / "outputs/evaluation", bundle, b)
    assert not integration.integrate(root, bundle, strict=True)
    (root / "outputs/evaluation/errors.md").write_text("")
    with pytest.raises(ValueError, match="Empty"):
        integration.integrate(root, bundle)


def test_strict_stages_in_order_and_reuses(team, monkeypatch):
    root, bundle = team
    called = []

    def launch(root, action, arguments):
        if "--help" in arguments:
            return
        folder = arguments[arguments.index("--output-dir") + 1]
        called.append(action)
        if action == "baseline":
            fake_baselines(folder, bundle)
        else:
            assert (root / "outputs/baselines/baseline.json").is_file()
            assert all(
                arguments[arguments.index("--" + n) + 1].is_file() for n in integration.BASELINES
            )
            fake_comparison(
                folder, bundle, json.loads((root / "outputs/baselines/baseline.json").read_bytes())
            )

    monkeypatch.setattr(integration, "invoke", launch)
    for _ in range(2):
        assert not integration.integrate(root, bundle, strict=True)
    assert called == ["baseline", "evaluate"]


def test_invalid_staging_never_published(team, monkeypatch):
    root, bundle = team

    def broken(root, action, arguments):
        if "--help" not in arguments:
            arguments[arguments.index("--output-dir") + 1].mkdir()

    monkeypatch.setattr(integration, "invoke", broken)
    with pytest.raises(FileNotFoundError):
        integration.integrate(root, bundle, strict=True)
    assert not (root / "outputs/baselines").exists()


@pytest.mark.parametrize("change", ["dataset", "predictions", "rows", "metric", "range"])
def test_stale_or_impossible_reports(team, change):
    root, bundle = team
    folder = root / "outputs/baselines"
    report = fake_baselines(folder, bundle)
    if change == "dataset":
        report["dataset_sha256"] = "wrong"
    elif change == "predictions":
        report["prediction_sha256"] = {}
    elif change == "rows":
        report["rows"] = 1
    elif change == "metric":
        report["models"]["logreg"]["mean_macro_f1"] = 1.5
    else:
        report["models"]["majority"]["mean_width"] = -1
    (folder / "baseline.json").write_text(json.dumps(report))
    with pytest.raises(ValueError):
        integration.baseline_files(folder, bundle)


@pytest.mark.parametrize("change", ["matrix", "classes", "seed", "lineage", "summary"])
def test_invalid_comparison(team, change):
    root, bundle = team
    b = fake_baselines(root / "outputs/baselines", bundle)
    folder = root / "outputs/evaluation"
    report = fake_comparison(folder, bundle, b)
    entry = report["models"]["mlp"]
    if change == "matrix":
        entry["per_metric"]["AV"]["confusion_matrix"]["matrix"][0][0] = 3
    elif change == "classes":
        entry["per_metric"]["PR"]["per_class"] = {}
    elif change == "seed":
        report["r2r_seed"]["rows"] = 0
    elif change == "lineage":
        report["prediction_sha256"]["mlp"] = "incorrect"
    else:
        entry["mean_macro_f1"] = 0.7
    (folder / "comparison.json").write_text(json.dumps(report))
    with pytest.raises(ValueError):
        integration.comparison_files(folder, bundle, b)


def test_nonstandard_adapter_needs_explicit_mapping(tmp_path):
    (tmp_path / "src/unknown_baseline").mkdir(parents=True)
    with pytest.raises(ValueError, match="Unmapped"):
        integration.integrate(tmp_path, None)


def test_missing_output_from_present_cli(team, monkeypatch):
    root, bundle = team
    monkeypatch.setattr(integration, "invoke", lambda *a: None)
    with pytest.raises(ValueError, match="no result"):
        integration.integrate(root, bundle, strict=True)
    assert not (root / "outputs/baselines").exists()


@pytest.mark.parametrize("first", ["baseline", "evaluate"])
def test_automatic_integration_either_merge_order(team, monkeypatch, capsys, first):
    """Neither member, either member, then both. Verify actual CLI selection and reuse."""
    from r2r_project import cli

    root, bundle = team
    monkeypatch.delenv("R2R_BASE_SHA", raising=False)
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.setattr(cli, "validate", lambda: bundle)
    monkeypatch.setattr(cli, "describe", lambda b: None)
    called = []
    mains = {}
    for action, name in integration.ENTRY.items():
        package = root / "src" / name
        package.rename(root / name)
        mains[action] = root / name

    def deliver(action):
        package = mains[action]
        package.rename(root / "src" / package.name)

    def generate(root, action, arguments):
        if "--help" in arguments:
            return
        called.append(action)
        out = arguments[arguments.index("--output-dir") + 1]
        if action == "baseline":
            fake_baselines(out, bundle)
        else:
            assert all(
                arguments[arguments.index("--" + m) + 1].is_file()
                for m in ("mlp", "majority", "logreg")
            )
            fake_comparison(
                out, bundle, json.loads((root / "outputs/baselines/baseline.json").read_bytes())
            )

    monkeypatch.setattr(integration, "invoke", generate)
    (root / integration.NEURAL).parent.mkdir(parents=True)
    (root / integration.NEURAL).write_bytes(b"synthetic")
    command = ["integration-check", "--auto"]
    assert cli.main(command) == 0
    assert "PENDING TEAM COMPONENTS" in capsys.readouterr().out
    deliver(first)
    assert cli.main(command) == 0
    assert "PENDING TEAM COMPONENTS" in capsys.readouterr().out
    assert called == (["baseline"] if first == "baseline" else [])
    deliver("evaluate" if first == "baseline" else "baseline")
    for _ in range(2):
        assert cli.main(command) == 0
        log = capsys.readouterr().out
        assert "Automatic mode: STRICT" in log and "FULL INTEGRATION PASSED" in log
    assert called == ["baseline", "evaluate"]
    (root / "outputs/evaluation/errors.md").write_text("")
    assert cli.main(command) == 1
    assert "FULL INTEGRATION PASSED" not in capsys.readouterr().out


def test_automatic_integration_fails_if_owner_removed(team):
    import shutil
    import subprocess

    root, _ = team

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, check=True, text=True
        ).stdout.strip()

    git("init", "--quiet")
    git("add", "src")
    git(
        "-c",
        "user.name=CI",
        "-c",
        "user.email=ci@example.invalid",
        "-c",
        "commit.gpgSign=false",
        "commit",
        "--quiet",
        "-m",
        "synthetic fixture",
    )
    before = git("rev-parse", "HEAD")
    assert integration.automatic_plan(root, before) == (True, None)
    shutil.rmtree(root / "src" / integration.ENTRY["baseline"])
    with pytest.raises(ValueError, match="adapter removed"):
        integration.automatic_plan(root, before)


def test_automatic_mode_rejects_invalid_comparison_ref(tmp_path):
    with pytest.raises(ValueError, match="Invalid comparison commit"):
        integration.automatic_plan(tmp_path, "--help")


def test_native_evaluator_readiness(tmp_path):
    path = tmp_path / "evaluation/evaluate.py"
    path.parent.mkdir()
    path.touch()
    assert integration.automatic_plan(tmp_path) == (False, None)
    cli = tmp_path / "src/cvss_baselines/__main__.py"
    cli.parent.mkdir(parents=True)
    cli.touch()
    assert integration.automatic_plan(tmp_path) == (True, None)
    with pytest.raises(ValueError, match="Incomplete Member C"):
        integration.member_c.reference(tmp_path, None)


def test_published_evaluator_on_isolated_inputs(tmp_path, capsys):
    from cvss_neural.config import ROOT

    if not (ROOT / "evaluation").is_dir():
        pytest.skip("The published evaluator is available on main after PR #1")
    df = pd.DataFrame(
        {
            "group_id": ["sample1", "sample2"],
            "split": ["test", "test"],
            "text": ["Synthetic one", "Synthetic two"],
            **{m: ["X", "Y"] for m in METRICS},
        }
    )
    predictions = df.rename(columns={m: m + "_pred" for m in METRICS})
    paths = {key: tmp_path / (key + ".parquet") for key in integration.BASELINES}
    for path in paths.values():
        predictions.to_parquet(path, index=False)
    perfect = {"mean_macro_f1": 1.0, "exact_vector_match": 1.0}
    bundle = SimpleNamespace(
        frame=df, predictions=predictions, results={"model": {"test": perfect}}
    )
    seeds = pd.Series({"sample2": "fixture"})
    baseline = {"models": {key: dict(perfect) for key in paths}}
    integration.member_c.compare_team(ROOT, bundle, seeds, paths, baseline)
    assert "r2r, 1 groups" in capsys.readouterr().out
    baseline["models"]["logreg"]["mean_macro_f1"] = 0.0
    with pytest.raises(ValueError, match="disagrees"):
        integration.member_c.compare_team(ROOT, bundle, seeds, paths, baseline)
