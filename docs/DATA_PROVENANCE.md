# Data provenance · Project 3

| Record | Verified value or recorded provenance |
|---|---|
| Dataset source | [OSV PyPI ZIP endpoint](https://storage.googleapis.com/osv-vulnerabilities/PyPI/all.zip) |
| Download date recorded in manifest | 2026-12-20 |
| Frozen ZIP SHA-256 | `ff72288e329d9f6b9a75a7a65811553aa479732ac6b42a5373df49e3870fddaa` |
| Processed Parquet SHA-256 | `c06c203f0fb61df25c79e0a7a177636c48ae67cc8acdead04867511a028b98f6` |
| Attribution recorded in dataset manifest | OSV data: CC-BY 4.0, Open Source Vulnerabilities (OSV) PyPI feed and upstream advisory authors |
| Frozen ZIP availability | GitHub release listing contained no assets at 87d8cb2. The tracked repository contains the prepared data. |

[Attribution and CC BY 4.0 license text](https://creativecommons.org/licenses/by/4.0/) ·
[Dataset manifest](../data/processed/MANIFEST.json) ·
[Preparation summary](../data/processed/prepare_summary.json)

## Preparation and leakage checks

The ingestion report records 27,371 entries read, 0 rejected, 648
withdrawn, and 10,101 records with a CVSS v3 vector. The rejection CSV
records the source filename and reason. The alias graph covers all non-withdrawn
records, including records without a vector and alias-only ties, yielding 19,490
connected components. Scorable groups use the most frequent published vector,
breaking ties by advisory ID. The chosen record supplies the summary and details.
The date used for splitting is the earliest publication among the group's scored records.

The scrubber removes explicit vectors, scores, severity patterns, metric fragments,
and recognisable credentials. A normalised text fingerprint keeps the earliest
copy of duplicate text. The dataset contains 6,159 rows after dropping 10
duplicate texts. Sort by publication timestamp then group ID. The resulting splits
are 4,311 train, 924 validation and 924 test. Rounded calendar dates can touch
at boundaries. The verifier reproduces the full timestamp/group ordering rule.

Rare-class merges use training counts and predeclared rules in
`config/neural.toml`. The label spec preserves raw-to-mapped membership.
`AV=L+P` keeps both Local and Physical. Train-only TF-IDF feeds the neural heads.
Tuning and fit seeds are 42. The checked-in prediction and metrics fingerprints are
in `config/handoff.sha256`; the saved run ID is in `artifacts/metrics_test.json`.

## Frozen handoff

For this advisory snapshot, raw text and alias links cannot be reconstructed in full from the
selected rows. Only the published group IDs, contributing record IDs, normalised text hashes,
label mappings, timestamps and split membership can be checked directly from the tables.
The JSON summaries report the upstream alias and rejection counts. The raw path calls the
team's ingestion code in a fresh workspace. It compares the decoded table, derived labels,
split metadata and summary with the handoff.

## Reproduction paths

1. **Saved replay.** Install and run `python -m r2r_project reproduce`.
   It verifies the frozen Parquet and saved handoff without downloading current OSV files.
   `constraints.txt` records the tested direct dependencies. The original run's full
   environment lock and MLflow database were not included.
2. **Raw rebuild.** Obtain the archived bytes with the above digest from the team.
   Run `python -m r2r_project prepare --run rebuild --snapshot PATH`. It checks the
   ZIP before parsing and writes under the isolated run. The current OSV URL is mutable.
   Replay compares the decoded rows and label metadata and reports whether the Parquet
   bytes also match. Writer/library changes can affect Parquet bytes.

The archive omits raw text outside the cleaned dataset and leaves weights and local
tracking stores in the environment that produced them. Verify lineage and class
coverage before comparing a future checkpoint.
