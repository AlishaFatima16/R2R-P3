"""Command safety, stage isolation and offline presentation."""

import sqlite3
import subprocess
import sys

import pytest

from cvss_neural import METRICS
from cvss_neural.config import ROOT, load_config
from cvss_neural.data import SnapshotError, sha256_file
from r2r_project import cli, contracts, neural


@pytest.fixture(scope="module")
def verified():
    return contracts.validate()


def test_module_from_any_working_directory(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "r2r_project", "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    for command in cli.COMMANDS:
        assert command in result.stdout


@pytest.mark.parametrize(
    "command", ["help", "validate", "demo", "reproduce", "integration-check", "mlflow", "predict"]
)
def test_read_only_replay(verified, command, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(cli, "validate", lambda: verified)
    monkeypatch.setattr(cli, "ROOT", tmp_path)

    def forbidden(*a, **kw):
        pytest.fail("Unexpected training, registry load or external command")

    monkeypatch.setattr(neural, "neural", forbidden)
    monkeypatch.setattr(cli, "staged_run", forbidden)
    monkeypatch.setattr(cli, "smoke", forbidden)
    monkeypatch.setattr(cli, "load_config", lambda *args: load_config())
    for _ in range(2):
        assert cli.main([command]) == 0
    assert not list(tmp_path.iterdir())
    printed = capsys.readouterr().out
    if command in ("demo", "predict"):
        assert all(f"{m:>2} =" in printed for m in METRICS)
        assert "saved" in printed.lower()
    if command == "demo":
        assert "L+P" in printed and "0.6193" in printed and "0.3096" in printed
        assert "Member B: PENDING" in printed and "Member C: PENDING" in printed
        assert "MLflow:" in printed


def test_strict_missing_no_writes(verified, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "validate", lambda: verified)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    assert cli.main(["integration-check", "--strict"]) == 1
    assert "Strict integration" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("action", ["baseline", "evaluate"])
def test_missing_owner_is_actionable(action, verified, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "validate", lambda: verified)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    assert cli.main([action]) == 1
    assert "missing" in capsys.readouterr().err.lower()


def test_missing_and_invalid_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(neural, "RUNS", tmp_path / "outputs/member_d")
    monkeypatch.setattr(neural, "ROOT", tmp_path)
    (tmp_path / contracts.DATA).mkdir(parents=True)
    from shutil import copy2

    copy2(ROOT / contracts.DATA / "MANIFEST.json", tmp_path / contracts.DATA)
    bad = tmp_path / "other.zip"
    for _ in range(2):
        with pytest.raises(SnapshotError):
            neural.staged_run("prepare", "bad", bad)
        bad.write_bytes(b"arbitrary bytes")
        assert not (tmp_path / "outputs/member_d").exists()


def test_isolation_and_explicit_test_confirmation(tmp_path, monkeypatch):
    import shutil

    monkeypatch.setattr(neural, "ROOT", tmp_path)
    monkeypatch.setattr(neural, "RUNS", tmp_path / "outputs/member_d")
    with pytest.raises(ValueError, match="confirm"):
        neural.staged_run("train", "unapproved")
    for invalid in ["..", "C:/outside", "x/y", "../bad", ".git"]:
        with pytest.raises(ValueError):
            neural.workspace(invalid)
    for rel in ("src/cvss_neural", "artifacts", "config", contracts.DATA):
        (tmp_path / rel).mkdir(parents=True)
    shutil.copy2(ROOT / "config/neural.toml", tmp_path / "config")
    owner = tmp_path / "artifacts/best_params.json"
    owner.write_text("{}")
    (tmp_path / contracts.DATA / "keep.txt").write_text("data")

    def run(work, *args):
        assert work != tmp_path and not (work / "mlflow.db").exists()
        assert args[0] == "tune"
        (work / contracts.DATA / "keep.txt").write_text("private copy")

    monkeypatch.setattr(neural, "neural", run)
    neural.staged_run("tune", "dry", trials=1)
    assert (tmp_path / contracts.DATA / "keep.txt").read_text() == "data"
    with pytest.raises(ValueError, match="exists"):
        neural.staged_run("tune", "dry")
    assert owner.read_text() == "{}"


def test_db_probe_is_read_only(tmp_path, capsys):
    cfg = load_config()
    cfg["mlflow"]["tracking_uri"] = "sqlite:///store.db"
    db = tmp_path / "store.db"
    assert not neural.tracking(tmp_path, cfg)
    assert not db.exists()
    with sqlite3.connect(db) as con:
        con.executescript("""
            CREATE TABLE experiments (experiment_id INTEGER, name TEXT);
            CREATE TABLE runs (experiment_id INTEGER, lifecycle_stage TEXT);
            CREATE TABLE model_versions (name TEXT,status TEXT);
            INSERT INTO runs VALUES(1,'active');
        """)
        con.execute("INSERT INTO experiments VALUES(1,?)", (cfg["mlflow"]["experiment"],))
        con.execute(
            "INSERT INTO model_versions VALUES(?, 'READY')", (cfg["mlflow"]["registered_model"],)
        )
    con.close()
    original = sha256_file(db)
    assert neural.tracking(tmp_path, cfg)
    assert sha256_file(db) == original
    assert "1 ready" in capsys.readouterr().out


def test_no_model_inference_without_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(neural, "ROOT", tmp_path)
    monkeypatch.setattr(neural, "load_config", lambda *a: load_config())
    with pytest.raises(ValueError, match="registered"):
        neural.predict(None, "short test input")
    assert not (tmp_path / "mlflow.db").exists()


def test_path_and_args():
    args = cli.parser().parse_args(["tune", "--run", "study", "--trials", "1"])
    assert args.run == "study" and args.trials == 1
    for options in (
        ["tune", "--trials", "0"],
        ["train", "--trials", "1"],
        ["demo", "--smoke", "--live"],
        ["predict", "--strict"],
    ):
        with pytest.raises(SystemExit) as fail:
            cli.parser().parse_args(options)
        assert fail.value.code == 2


def test_committed_hash_and_demo_idempotence(tmp_path):
    watched = [
        p
        for folder in (ROOT / "artifacts", ROOT / contracts.DATA)
        for p in folder.rglob("*")
        if p.is_file()
    ]
    before = {p: sha256_file(p) for p in watched}
    original = (ROOT / "README.md").read_bytes()
    for _ in range(2):
        run = subprocess.run(
            [sys.executable, "-m", "r2r_project", "demo"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=120,
        )
        assert run.returncode == 0, run.stderr
        assert "SAVED" in run.stdout and "924" in run.stdout
    assert before == {p: sha256_file(p) for p in watched}
    assert original == (ROOT / "README.md").read_bytes()
