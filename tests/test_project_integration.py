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
