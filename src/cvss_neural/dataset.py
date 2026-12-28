"""Load the prepared dataset. Tuning asks only for train + val; only final.py asks for test."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import DATA_DIR
from .data import sha256_file


def load_dataset(splits: tuple[str, ...], data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, dict, dict]:
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    path = data_dir / manifest["dataset"]
    if sha256_file(path) != manifest["dataset_sha256"]:
        raise RuntimeError(f"{path} does not match MANIFEST.json; run `python -m cvss_neural prepare`")
    df = pd.read_parquet(path)
    spec = json.loads((data_dir / "label_spec.json").read_text(encoding="utf-8"))
    return df[df["split"].isin(splits)].reset_index(drop=True), spec, manifest
