"""Exercise a valid snapshot in a scratch checkout using the owner's unchanged CLI."""

import hashlib
import shutil

import pytest
from conftest import V_LOCAL, V_NET, osv, write_zip

from cvss_neural.config import ROOT, load_config
from cvss_neural.prepare import build_dataset, write_outputs
from r2r_project import cli, contracts, neural


def test_tiny_pinned_ingestion_matches_without_clobbering(tmp_path, monkeypatch, capsys):
    docs = {
        f"row-{i}.json": osv(
            f"TEST-{i:03d}",
            published=f"2020-{i % 12 + 1:02d}-01T00:00:00Z",
            summary=f"synthetic issue number {i}",
            vector=V_LOCAL if i % 2 else V_NET,
        )
        for i in range(30)
    }
    zipfile = write_zip(tmp_path / "fixture.zip", docs)
    checksum = hashlib.sha256(zipfile.read_bytes()).hexdigest()
    config = tmp_path / "config"
    config.mkdir()
    neural_config = ROOT / "config/neural.toml"
    settings = load_config()
    (config / "neural.toml").write_text(
        neural_config.read_text(encoding="utf8").replace(settings["snapshot"]["sha256"], checksum),
        encoding="utf8",
    )
    cfg = load_config(config / "neural.toml")
    folder = tmp_path / contracts.DATA
    write_outputs(*build_dataset(zipfile, cfg), folder, checksum, cfg)
    original = {p.name: p.read_bytes() for p in folder.iterdir()}
    package = ROOT / "src" / "cvss_neural"
    shutil.copytree(package, tmp_path / "src" / package.name)
    monkeypatch.setattr(neural, "ROOT", tmp_path)
    monkeypatch.setattr(neural, "RUNS", tmp_path / "outputs/member_d")
    monkeypatch.setattr(neural, "load_config", lambda: cfg)
    neural.staged_run("prepare", "frozen", zipfile)
    assert "match" in capsys.readouterr().out
    assert original == {p.name: p.read_bytes() for p in folder.iterdir()}


def test_no_leakage_into_official_evaluation(verified_inputs, monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("final evaluation called without permission")

    monkeypatch.setattr(cli, "validate", lambda: verified_inputs)
    monkeypatch.setattr(neural, "neural", deny)
    assert cli.main(["train", "--run", "safe-check"]) == 1


@pytest.fixture
def verified_inputs():
    return object()


def test_json_ambiguity(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('{"split":"train","split":"test"}')
    with pytest.raises(ValueError, match="duplicate"):
        contracts.read_json(p)


def test_input_archive_is_not_downloaded(tmp_path, monkeypatch, capfd):
    import urllib.request

    def forbidden(*args, **kwargs):
        pytest.fail("network requested during raw rebuild")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    assert cli.main(["prepare", "--run", "absent", "--snapshot", str(tmp_path / "absent.zip")]) == 1
    assert "not found" in capfd.readouterr().err
