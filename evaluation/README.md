# Project 3 | Comparative evaluation and error analysis

## Findings

Across [924 test groups](reports/all/analysis.md), logistic regression led on
mean macro-F1 (0.636, versus 0.619 for the MLP and 0.310 for majority).
The MLP predicted 161 complete vectors correctly, compared with 136 for
logistic regression and one for majority. Macro-F1 weights classes equally
within each metric. Exact match gives credit only if all eight labels agree
on the same group, so the ranking depends on the intended use.

Logistic regression led on six metrics. It recovered 91 of 145 changed-scope
cases versus 73 for the MLP. For adjacent attack vector, it recovered three
of nine versus one for the MLP. Two extra correct predictions matter here
because the class is so small. The MLP led on user interaction and availability.

Two user-interaction errors illustrate why text alone can be ambiguous.
BIT-brotli-2026-111497 describes remote corruption during decoding. Logistic
regression correctly predicted no interaction, while the MLP predicted required.
BIT-pillow-2026-112396 describes saving a TIFF in memory. The MLP correctly
predicted no interaction, while logistic regression predicted required.
An application can process an image automatically. A verb such as "saving"
does not establish that a separate user must act. These examples illustrate
the distinction, without identifying which words drove either prediction.

In the [232 R2R groups](reports/r2r/analysis.md), mean macro-F1 was close
(0.582 logistic, 0.578 MLP), while exact match favored the MLP (20.3% vs
14.7%). These are descriptive results on a selected subset of the same test
set. They cannot establish an independent replication or a significant gap.

## Reproduce the comparison

Run from the Project 3 root with the project dependencies installed. For evaluation
alone, pandas, pyarrow, scikit-learn and threadpoolctl suffice. Put the full
R2R-P2 checkout alongside R2R-P3 or pass its data/r2r_export path via --export.

```powershell
python evaluation/benchmark.py
python -m unittest discover -s evaluation -p "test_*.py" -v
```

The benchmark verifies the dataset checksum against the neural run and aligns
the committed MLP predictions by group ID. For independent reference results
it fits majority and class-balanced logistic regression (C=1) using only train.
TF-IDF uses scrubbed word unigrams and bigrams, sublinear term frequency,
Unicode accent stripping, min_df=3 and at most 50,000 features. No tuning uses
the test split. To evaluate another baseline submission, pass
`--baselines majority.parquet logistic.parquet --output evaluation/results`.
Both files should follow artifacts/predictions_mlp_test.parquet (group_id,
split=test and one column per metric ending in _pred) or use the CSV format below.

The source parquet has no package column. We join group_id and record_ids to
the November 15 R2R export's id, ids and aliases across 120 seed packages.
Each matched group counts once, even with several packages. The OSV dataset
is newer (December 20), so unmatched groups may include newer seed advisories.
See reports/seed_matches.csv for the exact membership. The full error CSVs
are generated locally to avoid duplicating long advisory texts in Git.

## Standalone CSV inputs

Use one CSV per model and a separate reference CSV. Each file needs one row
per test group, keyed by group_id. IDs must match exactly across files. Order
does not matter. If split is present, every value must be test.

- Use AV, AC, PR, UI, S, C, I, A as headers. The reference also accepts true_
  prefixes and predictions accept pred_ prefixes. All labels must already use
  the same training-derived mapping, including any merged classes.
- Reference rows also require packages (or package), plus scrubbed text
  (or summary and/or details). Separate multiple names with |, comma or
  semicolon. Quote CSV fields containing commas or line breaks.
- r2r_seeds.txt contains 120 names from the checked R2R-P2 packages.csv
  at main snapshot 33f6af8, both tiers. A group matches if any normalised name
  matches. Use --seeds to specify a different frozen list, one name per line.
- Before comparing, verify all teams used the same alias grouping, dates,
  label version, scrubbing and class maps. ID matching cannot prove these.

## Run from this folder

```powershell
python evaluate.py --truth truth.csv --majority majority.csv --logistic logistic.csv --neural neural.csv --output results
```

Choose an empty output folder. The all and r2r folders each contain summary,
metrics, per_class, confusion and errors CSVs plus analysis.md. With no seed
matches the program writes a notice instead of calculating undefined scores.

Macro-F1 uses the union of observed reference and model classes per metric in
each slice to apply the same denominator across models. Undefined F1 or
precision is zero. Recall for a class with no support is blank. Balanced
accuracy averages recall over reference classes with support. Exact match
requires agreement on all eight mapped labels. Confusion matrices are stored
in long form with actual rows, predicted columns and integer counts.

The report compares errors in both directions and identifies frequent neural
confusions. Review the full scrubbed text in errors.csv before attributing
an error to a missing clue. The snippets are selected by ID for reproducibility.
No model performance can be inferred from the identity tests.

## Tests

Point R2R_EXPORT at the full export in the Project 2 checkout.

```powershell
$env:R2R_EXPORT = "..\..\R2R-P2\data\r2r_export"
python -m unittest -v test_real
```

Tests read real records with CVSS v3 vectors and summaries. They verify seed
membership, CSV round trips, duplicate and missing ID rejection, order
independence and the identity property of each score. A separate check uses
the most frequent labels in earlier records to exercise error counting on
later records. These records do not
replace the team's held-out OSV groups. No model output is bundled.
