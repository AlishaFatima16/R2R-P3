"""Read the frozen OSV PyPI snapshot.

Lessons from Projects 1 and 2:
* the snapshot is verified by sha256 before anything is read;
* a malformed record is rejected with a reason and skipped: one bad record never crashes the run.
Withdrawn records and records without a CVSS v3 vector are not errors; they are counted.
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import METRICS


class SnapshotError(RuntimeError):
    """The snapshot file is missing or is not the one the config pins."""


_VALUES = {"AV": "NALP", "AC": "LH", "PR": "NLH", "UI": "NR", "S": "UC", "C": "NLH", "I": "NLH",
           "A": "NLH"}
V3_PREFIX = re.compile(r"^CVSS:3\.[01]/")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_snapshot(path: str | Path, expected_sha256: str) -> None:
    path = Path(path)
    if not path.exists():
        raise SnapshotError(f"snapshot not found: {path} (see README, 'Get the data')")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise SnapshotError(f"snapshot checksum mismatch: {actual} != {expected_sha256}")


def parse_vector(vector: str) -> dict[str, str]:
    """The 8 base metrics of a CVSS v3.0/3.1 vector. Raises ValueError if it is not valid."""
    if not isinstance(vector, str) or not V3_PREFIX.match(vector):
        raise ValueError(f"not a CVSS v3 vector: {vector!r}")
    parts = dict(p.split(":", 1) for p in vector.split("/")[1:] if ":" in p)
    out = {}
    for m in METRICS:
        v = parts.get(m)
        if v is None or len(v) != 1 or v not in _VALUES[m]:
            raise ValueError(f"metric {m} missing or invalid in {vector!r}")
        out[m] = v
    return out


@dataclass
class Snapshot:
    records: pd.DataFrame                       # non-withdrawn, parsed records (with or without v3)
    rejects: list[dict] = field(default_factory=list)
    counts: dict = field(default_factory=dict)


def read_snapshot(zip_path: str | Path) -> Snapshot:
    rows, rejects = [], []
    counts = {"read": 0, "rejected": 0, "withdrawn": 0, "no_v3": 0, "with_v3": 0}
    with zipfile.ZipFile(zip_path) as z:
        for name in sorted(z.namelist()):
            counts["read"] += 1
            try:
                doc = json.loads(z.read(name))
                rec = _parse(doc)
            except json.JSONDecodeError as exc:
                rejects.append({"file": name, "reason": "invalid_json", "detail": str(exc)[:200]})
                continue
            except ValueError as exc:
                reason, _, detail = str(exc).partition(": ")
                rejects.append({"file": name, "reason": reason, "detail": detail[:200]})
                continue
            if rec is None:
                counts["withdrawn"] += 1
                continue
            counts["with_v3" if rec["vector"] else "no_v3"] += 1
            rows.append(rec)
    counts["rejected"] = len(rejects)
    cols = ["record_id", "aliases", "published_at", "summary", "details", "vector"]
    return Snapshot(pd.DataFrame(rows, columns=cols), rejects, counts)


def _parse(doc) -> dict | None:
    """One OSV record -> dict, None if withdrawn. ValueError('<reason>: <detail>') if malformed."""
    if not isinstance(doc, dict):
        raise ValueError("unexpected_structure: top level is not an object")
    rid = doc.get("id")
    if not isinstance(rid, str) or not rid.strip():
        raise ValueError("missing_id: record has no id")
    if doc.get("withdrawn"):
        return None
    try:
        published = pd.Timestamp(doc["published"])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"bad_published: {rid}: {exc}") from None
    published = published.tz_localize("UTC") if published.tzinfo is None else published.tz_convert("UTC")
    aliases = doc.get("aliases") or []
    if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
        raise ValueError(f"unexpected_structure: {rid}: aliases is not a list of strings")
    vector = None
    for sev in doc.get("severity") or []:
        if isinstance(sev, dict) and sev.get("type") == "CVSS_V3":
            try:
                parse_vector(sev.get("score"))
            except ValueError as exc:
                raise ValueError(f"bad_vector: {rid}: {exc}") from None
            vector = sev["score"]
            break
    return {"record_id": rid, "aliases": sorted(set(aliases) - {rid}), "published_at": published,
            "summary": (doc.get("summary") or "").strip(), "details": (doc.get("details") or "").strip(),
            "vector": vector}
