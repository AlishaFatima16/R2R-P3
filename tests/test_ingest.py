import pytest

from cvss_neural.alias import assign_groups
from cvss_neural.data import SnapshotError, parse_vector, read_snapshot, verify_snapshot
from conftest import V_LOCAL, V_NET, osv, write_zip


def test_transitive_alias_chain_through_a_record_without_vector(tmp_path):
    z = write_zip(tmp_path / "s.zip", {
        "A.json": osv("GHSA-a", aliases=["PYSEC-b"], vector=V_NET),
        "B.json": osv("PYSEC-b", aliases=["CVE-c"]),            # no vector, but links A and C
        "C.json": osv("CVE-c", vector=V_NET),
        "D.json": osv("GHSA-d", vector=V_LOCAL)})
    recs = read_snapshot(z).records
    g = dict(zip(recs["record_id"], assign_groups(recs)))
    assert g["GHSA-a"] == g["CVE-c"] == g["PYSEC-b"] == "CVE-c"   # smallest id is the group id
    assert g["GHSA-d"] == "GHSA-d"


def test_bad_records_are_rejected_not_fatal(tmp_path):
    z = write_zip(tmp_path / "s.zip", {
        "ok.json": osv("GHSA-ok", vector=V_NET),
        "broken.json": "{ not json",
        "noid.json": {"published": "2020-01-01T00:00:00Z"},
        "baddate.json": osv("GHSA-x", published="not a date", vector=V_NET),
        "badvec.json": osv("GHSA-y", vector="CVSS:3.1/AV:Q/AC:L")})
    snap = read_snapshot(z)
    assert {r["file"]: r["reason"] for r in snap.rejects} == {
        "broken.json": "invalid_json", "noid.json": "missing_id",
        "baddate.json": "bad_published", "badvec.json": "bad_vector"}
    assert list(snap.records["record_id"]) == ["GHSA-ok"]


def test_withdrawn_and_no_vector_are_counted_not_rejected(tmp_path):
    z = write_zip(tmp_path / "s.zip", {
        "w.json": osv("GHSA-w", vector=V_NET, withdrawn="2021-01-01T00:00:00Z"),
        "n.json": osv("GHSA-n"), "v.json": osv("GHSA-v", vector=V_NET)})
    snap = read_snapshot(z)
    assert snap.counts == {"read": 3, "rejected": 0, "withdrawn": 1, "no_v3": 1, "with_v3": 1}


def test_checksum_mismatch_and_missing_file_raise(tmp_path):
    z = write_zip(tmp_path / "s.zip", {"v.json": osv("GHSA-v", vector=V_NET)})
    with pytest.raises(SnapshotError, match="mismatch"):
        verify_snapshot(z, "0" * 64)
    with pytest.raises(SnapshotError, match="not found"):
        verify_snapshot(tmp_path / "missing.zip", "0" * 64)


def test_parse_vector():
    assert parse_vector(V_LOCAL) == {"AV": "L", "AC": "H", "PR": "L", "UI": "R", "S": "U",
                                     "C": "L", "I": "N", "A": "N"}
    for bad in ["CVSS:4.0/AV:N/AC:L", "AV:N/AC:L", "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H"]:
        with pytest.raises(ValueError):
            parse_vector(bad)
