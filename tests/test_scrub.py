from cvss_neural.scrub import normalise, scrub


def test_scrub_removes_label_revealing_text():
    t = ("Base Score 9.8 CRITICAL. CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H. "
         "Attack Vector: Network | Privileges Required: None. A high-severity flaw (9.8), 7.5/10. "
         "Severity: High")
    out = scrub(t)
    for leaked in ("9.8", "7.5", "CVSS", "AV:N", "Network", "None", "high-severity", "Severity: High",
                   "CRITICAL"):
        assert leaked not in out, leaked


def test_scrub_keeps_versions_and_ordinary_prose():
    t = "Fixed in 2.4.1 and 1.0.1. The attack vector is a crafted request over the network."
    assert scrub(t) == t


def test_normalise_detects_trivial_duplicates():
    assert normalise("SQL  Injection, in Foo!") == normalise("sql injection in foo")


def test_scrub_removes_credential_shaped_strings():
    # built at run time so this file itself contains nothing that looks like a credential
    fakes = ["AKIA" + "ABCDEFGH" * 2, "aB3" * 13 + "x", "sk-" + "a1" * 16,
             "eyJ" + "a" * 12 + "." + "b" * 12 + "." + "c" * 12, "admin:" + "hunter2@"]
    private = "-----BEGIN RSA " + "PRIVATE KEY----- MIIabc123 -----END RSA " + "PRIVATE KEY-----"
    out = scrub(f"keys {' '.join(fakes[:4])} at http://{fakes[4]}host/x and {private} end")
    for leaked in [*fakes, "MIIabc123"]:
        assert leaked not in out
    assert "host/x" in out and out.endswith("end")
