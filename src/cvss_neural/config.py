"""Settings from config/neural.toml; all paths are resolved from the project root."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"          # the handover package
DATASET = DATA_DIR / "cvss_v1.parquet"


def load_config(path: str | Path | None = None) -> dict:
    with open(Path(path) if path else ROOT / "config" / "neural.toml", "rb") as fh:
        return tomllib.load(fh)


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p
