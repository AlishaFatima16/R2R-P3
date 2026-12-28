"""Build the leakage-safe dataset cvss_v1.parquet from the frozen snapshot.

Steps, in order:
1. read + verify the snapshot (bad records rejected, not fatal);
2. transitive alias groups over all non-withdrawn records;
3. one row per group that has a CVSS v3 vector: majority vector (ties -> record with the
   smallest id), text = summary + details of that record, date = earliest publication;
4. scrub label-revealing text; drop groups whose text is empty or a duplicate of an earlier one;
5. time-ordered split by publication date: oldest 70% train, next 15% validation, newest 15% test;
6. rare-class merging decided from TRAINING labels only, then applied to every split;
7. sorted, atomic write (temp file + rename): a rerun gives an identical file.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import pandas as pd

from . import METRICS
from .alias import assign_groups, component_stats
from .data import parse_vector, read_snapshot, sha256_file
from .scrub import normalise, scrub


def resolve_groups(records: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """One row per alias group with a v3 vector. Returns (rows, number of groups whose
    records disagree on the vector)."""
    v3 = records[records["vector"].notna()]
    rows, conflicts = [], 0
    for gid, g in v3.groupby("group_id", sort=True):
        counts = Counter(g["vector"])
        top = max(counts.values())
        if len(counts) > 1:
            conflicts += 1
        winners = {v for v, n in counts.items() if n == top}
        rep = g[g["vector"].isin(winners)].sort_values("record_id").iloc[0]
        rows.append({"group_id": gid, "record_ids": ",".join(sorted(g["record_id"])),
                     "published_at": g["published_at"].min(), "vector": rep["vector"],
                     "raw_text": f"{rep['summary']}\n\n{rep['details']}".strip()})
    return pd.DataFrame(rows), conflicts


def time_split(df: pd.DataFrame, train_frac: float, val_frac: float) -> pd.Series:
    order = df.sort_values(["published_at", "group_id"]).index
    n = len(order)
    n_tr, n_va = int(round(n * train_frac)), int(round(n * val_frac))
    split = pd.Series("test", index=df.index)
    split.loc[order[:n_tr]] = "train"
    split.loc[order[n_tr:n_tr + n_va]] = "val"
    return split


def fit_label_mapping(train_raw: pd.DataFrame, merge_into: dict, min_count: int) -> dict:
    """Decide merges from TRAINING labels only.

    A class with fewer than `min_count` training examples is merged into the target fixed in the
    config. Returns {metric: {"map": raw->label, "classes": {label: [members]}, "train_counts": ..}}.
    """
    spec = {}
    for m in METRICS:
        counts = Counter(train_raw[m])
        all_values = sorted(set(counts) | set(merge_into.get(m, {})) | set(merge_into.get(m, {}).values()))
        target = {v: v for v in all_values}
        for v in all_values:
            dest = merge_into.get(m, {}).get(v)
            if dest is not None and counts.get(v, 0) < min_count:
                target[v] = dest
        members: dict[str, list[str]] = {}
        for v, d in target.items():
            members.setdefault(d, []).append(v)
        name = {d: "+".join(sorted(vs)) for d, vs in members.items()}
        spec[m] = {"map": {v: name[target[v]] for v in all_values},
                   "classes": {name[d]: sorted(vs) for d, vs in sorted(members.items())},
                   "train_counts": dict(sorted(counts.items())),
                   "merged": sorted(v for v in all_values if target[v] != v)}
    return spec


def apply_mapping(raw: pd.DataFrame, spec: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=raw.index)
    for m in METRICS:
        mapping = spec[m]["map"]
        unknown = set(raw[m]) - set(mapping)
        if unknown:   # a value never seen in training and with no merge target
            raise ValueError(f"{m}: value(s) {sorted(unknown)} not covered by the label mapping")
        out[m] = raw[m].map(mapping)
    return out


def build_dataset(zip_path: str | Path, cfg: dict) -> tuple[pd.DataFrame, dict, dict, list]:
    p = cfg["prepare"]
    snap = read_snapshot(zip_path)
    recs = snap.records.copy()
    recs["group_id"] = assign_groups(recs)
    groups, conflicts = resolve_groups(recs)

    groups["text"] = groups["raw_text"].map(scrub).str.slice(0, p["max_text_chars"])
    collapsed = groups["raw_text"].str.replace(r"\s+", " ", regex=True).str.strip()
    groups["scrub_changed"] = groups["text"] != collapsed.str.slice(0, p["max_text_chars"])
    empty = groups["text"].str.len() == 0
    groups = groups[~empty]
    groups["text_hash"] = groups["text"].map(lambda t: hashlib.sha1(normalise(t).encode()).hexdigest())
    groups = groups.sort_values(["published_at", "group_id"])
    dup = groups["text_hash"].duplicated(keep="first")      # keep the earliest copy
    groups = groups[~dup].reset_index(drop=True)

    groups["split"] = time_split(groups, p["train_frac"], p["val_frac"])
    raw = pd.DataFrame([parse_vector(v) for v in groups["vector"]], index=groups.index)
    spec = fit_label_mapping(raw[groups["split"] == "train"], p["merge_into"], p["min_train_count"])
    labels = apply_mapping(raw, spec)

    out = pd.concat([groups[["group_id", "record_ids", "published_at", "split", "text", "text_hash",
                             "vector"]], labels, raw.add_suffix("_raw")], axis=1)
    out = out.sort_values(["published_at", "group_id"]).reset_index(drop=True)
    summary = {"snapshot": snap.counts, "alias": component_stats(recs["group_id"]),
               "groups_with_v3": int(len(groups) + dup.sum() + empty.sum()),
               "vector_conflict_groups": conflicts, "empty_text_dropped": int(empty.sum()),
               "duplicate_text_dropped": int(dup.sum()),
               "texts_changed_by_scrub": int(groups["scrub_changed"].sum()),
               "rows": len(out), "split_rows": out["split"].value_counts().to_dict(),
               "split_dates": {s: [str(d["published_at"].min().date()), str(d["published_at"].max().date())]
                               for s, d in out.groupby("split")}}
    return out, spec, summary, snap.rejects


def write_atomic_bytes(data: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_outputs(df: pd.DataFrame, spec: dict, summary: dict, rejects: list, out_dir: Path,
                  snapshot_sha: str, cfg: dict) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "cvss_v1.parquet.tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out_dir / "cvss_v1.parquet")
    write_atomic_bytes((json.dumps(spec, indent=2) + "\n").encode(), out_dir / "label_spec.json")
    write_atomic_bytes((json.dumps(summary, indent=2, default=str) + "\n").encode(),
                       out_dir / "prepare_summary.json")
    rej = pd.DataFrame(rejects, columns=["file", "reason", "detail"])
    write_atomic_bytes(rej.to_csv(index=False, lineterminator="\n").encode(), out_dir / "rejected.csv")
    manifest = {"dataset": "cvss_v1.parquet",
                "dataset_sha256": sha256_file(out_dir / "cvss_v1.parquet"),
                "snapshot_url": cfg["snapshot"]["url"], "snapshot_sha256": snapshot_sha,
                "snapshot_downloaded": cfg["snapshot"]["downloaded"],
                "rows": len(df), "split_rows": df["split"].value_counts().to_dict(),
                "prepare_settings": cfg["prepare"], "license": "OSV data: CC-BY 4.0"}
    write_atomic_bytes((json.dumps(manifest, indent=2) + "\n").encode(), out_dir / "MANIFEST.json")
    return manifest
