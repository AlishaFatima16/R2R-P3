import hashlib

import pandas as pd

from cvss_neural import METRICS
from cvss_neural.prepare import build_dataset, fit_label_mapping, resolve_groups, write_outputs
from conftest import V_LOCAL, V_NET, osv, write_zip


def _snapshot(tmp_path, n=40):
    docs = {}
    for i in range(n):
        vec = V_NET if i % 3 else V_LOCAL
        docs[f"{i}.json"] = osv(f"GHSA-{i:03d}", published=f"20{10 + i // 4:02d}-0{1 + i % 4}-01T00:00:00Z",
                                vector=vec, summary=f"issue number {i} in module {i * 7}",
                                aliases=[f"CVE-{i:03d}"])
        if i % 5 == 0:   # a second record of the same issue, linked by alias
            docs[f"{i}b.json"] = osv(f"PYSEC-{i:03d}", aliases=[f"CVE-{i:03d}"], vector=vec)
    docs["dup.json"] = osv("GHSA-dup", published="2030-01-01T00:00:00Z", vector=V_NET,
                           summary="Issue number 1 in module 7!")      # duplicate text of GHSA-001
    return write_zip(tmp_path / "s.zip", docs)


def test_rerun_produces_identical_files(tmp_path, cfg):
    z = _snapshot(tmp_path)
    hashes = []
    for _ in range(2):
        df, spec, summ, rej = build_dataset(z, cfg)
        write_outputs(df, spec, summ, rej, tmp_path / "out", "x" * 64, cfg)
        hashes.append(hashlib.sha256((tmp_path / "out" / "cvss_v1.parquet").read_bytes()).hexdigest())
    assert hashes[0] == hashes[1]
    assert not list((tmp_path / "out").glob("*.tmp"))


def test_no_group_or_text_crosses_splits_and_split_is_time_ordered(tmp_path, cfg):
    df, _, summ, _ = build_dataset(_snapshot(tmp_path), cfg)
    assert df["group_id"].is_unique and df["text_hash"].is_unique
    assert summ["duplicate_text_dropped"] == 1
    last_train = df[df.split == "train"]["published_at"].max()
    assert df[df.split == "val"]["published_at"].min() >= last_train
    assert df[df.split == "test"]["published_at"].min() >= df[df.split == "val"]["published_at"].max()


def test_label_mapping_uses_training_labels_only():
    train = pd.DataFrame({m: ["N"] * 60 + ["L"] * 60 for m in METRICS})
    train["AV"] = ["N"] * 100 + ["L"] * 15 + ["A"] * 5                 # A rare in train
    merge = {"AV": {"A": "L", "P": "L"}}
    spec = fit_label_mapping(train, merge, min_count=10)
    assert spec["AV"]["map"]["A"] == spec["AV"]["map"]["L"] == spec["AV"]["map"]["P"] == "A+L+P"
    assert spec["AV"]["merged"] == ["A", "P"]
    # the mapping is a function of the training frame alone: other splits cannot change it
    assert fit_label_mapping(train.copy(), merge, min_count=10) == spec


def test_conflicting_vectors_resolved_by_majority_then_smallest_id():
    recs = pd.DataFrame({"record_id": ["B", "A", "C"], "group_id": ["A"] * 3,
                         "published_at": pd.to_datetime(["2021-01-01", "2020-01-01", "2022-01-01"], utc=True),
                         "vector": [V_LOCAL, V_NET, V_LOCAL], "summary": ["b", "a", "c"], "details": ""})
    rows, conflicts = resolve_groups(recs)
    assert conflicts == 1 and rows.iloc[0]["vector"] == V_LOCAL and rows.iloc[0]["raw_text"] == "b"
    assert rows.iloc[0]["published_at"] == pd.Timestamp("2020-01-01", tz="UTC")
