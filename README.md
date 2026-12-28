# Project 3 · Predicting CVSS v3 Metrics from Advisory Text

Can a model predict the eight CVSS v3 base metrics from the title and description of
an OSV PyPI advisory? The pipeline groups aliases, removes label clues, splits by
publication time, fits TF-IDF on training text, and predicts AV, AC, PR, UI, S, C, I and A.
The task supports advisory triage and human review.

[Neural track technical guide](docs/NEURAL_TRACK.md) · [Model card](MODEL_CARD.md) ·
[Data provenance](docs/DATA_PROVENANCE.md)

## Run from a clean clone

PowerShell with Python 3.11 or later. Use `source .venv/bin/activate` on Linux.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pip check
python -m r2r_project demo
```

For the tested Python 3.12 stack, add `-c constraints.txt` to the install command.
On Linux, install the CPU wheel first with
`python -m pip install -c constraints.txt torch --index-url https://download.pytorch.org/whl/cpu`.
Use that same constraint file for the editable install. PyPI supplies the Windows CPU wheel.
The package requires Python 3.11 or later. The pinned replay stack and local verification use 3.12.

The default demo reads the checked-in Parquet files and saved neural metrics, displays one
eight-metric prediction, and reports whether MLflow and the team handoffs are available.
It uses the same checks as CI and leaves tracked inputs and reports intact.

## Targets

Run `python -m r2r_project <target> [flags]` after installation, or use `make <target>`.
For flags, pass `ARGS`, for example `make integration-check ARGS=--strict`.
`make install` bootstraps the development dependencies. `make help` describes the targets.

| Target | Behaviour |
|---|---|
| `test` | Run the complete pytest suite |
| `validate` | Verify frozen bytes, chronological splits, training-derived label map and delivered handoffs |
| `demo`, `reproduce` | Replay saved results. Reproduction also verifies a supplied `--snapshot PATH` |
| `prepare --run rebuild --snapshot PATH` | Verify and rebuild the frozen OSV ZIP in an isolated directory |
| `tune --run tuning --trials 1` | Run validation-only Optuna tuning and track the run locally |
| `train --run final-replay --confirm-final` | Use the saved parameters for an explicit refit, test evaluation and registration |
| `predict` | Show saved predictions for the first sorted test group |
| `predict --run final-replay --text "An advisory summary"` | Run inference from a trusted local registry |
| `mlflow --run final-replay` | Inspect the local experiment and registered versions. Add `--serve` for the UI on `127.0.0.1:5000` |
| `baseline`, `evaluate` | Invoke the delivered owner CLI when output is absent, or check its saved handoff |
| `integration-check` | Validate available handoffs and report missing prerequisites |
| `integration-check --strict` | Require both adapters and validate their saved or freshly produced outputs |

`demo --smoke` trains for one epoch on synthetic text. `demo --live --run final-replay`
uses the local registry. Saved metrics remain labelled as historical in both modes.
Isolated neural reruns live under `outputs/member_d/<run>/`. Choose a new ID for each
rerun. Only load registered models created from trusted, local code and artifacts.
Alisha’s original `python -m cvss_neural` commands remain available.

For the presentation, run the demo, identify the split boundaries and the merged class,
then show the tracked example. Use `predict` for the same row. The optional `--live` path
requires trusted local registry data. For an isolated validation run with MLflow, use
`python -m r2r_project tune --run validation-demo --trials 1` followed by
`python -m r2r_project mlflow --run validation-demo`. One trial checks logging and does
not reproduce the team's 20-trial study. CPU training can take several minutes.

## Verified saved neural experiment

| Test result on 924 groups | Mean macro-F1 | Exact eight-metric match |
|---|---:|---:|
| Shared TF-IDF and PyTorch MLP | 0.6193 | 0.1742 |
| Neural-track majority reference | 0.3096 | 0.0011 |

The majority reference comes from Alisha’s neural track. The Member B logistic regression and
Member C comparison are pending. Exact match uses the mapped classes, including `AV=L+P`.
See the [saved per-class reports](artifacts/results.md). The committed package includes the
processed data, predictions and metrics. Live inference requires local registered weights.
The public GitHub release list was empty when this handoff was checked.

## Demo sequence

1. Run `python -m r2r_project demo`. Point to the verified dataset fingerprint, the held-out
   dates, the class merge and the eight saved predictions.
2. Explain the independent majority reference. Use `python -m r2r_project baseline` and
   `python -m r2r_project evaluate` only after the owners supply their integrations.
3. Show the [training history](artifacts/training_history.csv) and saved MLflow run ID.
   A clean clone has neither a local registry nor a database. With a local study, inspect
   `python -m r2r_project mlflow --run tuning`. A validation trial has no final weights.
4. For a live CPU example without a registry, use `python -m r2r_project demo --smoke`.
   Only the synthetic text enters the one-epoch smoke path.

## Team and handoffs

| Owner | Scope | Current status |
|---|---|---|
| Alisha | OSV snapshot, grouping, scrubbing, splits, neural training, Optuna, independent majority reference and MLflow | Frozen handoff verified |
| Member B | Majority and TF-IDF logistic regression, CVSS 3.1 scores and ranges | Pending |
| Member C | Model comparison, class-wise reports, qualitative errors and R2R seed cohort | Pending |
| Muhammad Talha Tahir · Member D | Repository entry points, CI, replay, provenance, model card, demo and handoff validation | Implemented |

The following interfaces are proposed adapters until B and C publish their code. Changes to
their actual modules or filenames require an adapter update in `src/r2r_project/integration.py`.

**Predictions.** One Parquet per model for the full `test` split in the pinned
`data/processed/cvss_v1.parquet`. Columns are `group_id`, `split`, `model_name`,
`AV_pred`, `AC_pred`, `PR_pred`, `UI_pred`, `S_pred`, `C_pred`, `I_pred`, `A_pred`.
Every expected group appears once. Columns `<metric>_prob_<class>` are optional for B.
For any metric with probabilities, supply all its classes and values summing to one.
Use labels from `label_spec.json`, including the literal `L+P`. Use the `text`
column for model input. Keep `vector`, raw labels, IDs and metadata out of features.

**Member B.** Implement `python -m cvss_baselines --data-dir DIR --output-dir DIR`.
Under `outputs/baselines/`, supply `predictions_<model>_test.parquet`,
`ranges_<model>_test.parquet` and `baseline.json`. Use `majority` and `logreg`
for model IDs. Range files contain `group_id,score_min,score_max` with one ordered pair
per prediction. Exact scores use equal endpoints for unmerged vectors. An ambiguous
vector retains range semantics even if its endpoints coincide. The report contains
`models[model]` with `mean_macro_f1`, `exact_vector_match`, `coverage` in [0,1] and
`mean_width` in [0,10].

**Member C.** Implement
`python -m cvss_evaluation --data-dir DIR --output-dir DIR --mlp FILE --majority FILE --logreg FILE`. Under `outputs/evaluation/`, supply
`comparison.json` and `errors.md`. The report contains `models[model]` with
`mean_macro_f1`, `exact_vector_match`, and `per_metric[metric]` with `macro_f1`,
`balanced_accuracy`, `per_class[label]` precision/recall/f1, and
`confusion_matrix` with `labels` and `matrix`. Include `r2r_seed` with the cohort
`source`, row count `rows`, and `mean_macro_f1` keyed by `mlp`, `majority` and `logreg`.
Use the complete test population. For each matrix, sort the mapped labels, with observed classes
on rows and predictions on columns.

**Both reports.** Include `dataset_sha256`, `split: "test"`, `rows` and
`prediction_sha256` mapping every model ID to the SHA-256 of its Parquet bytes. Both CLIs
must support `--help` without side effects. Write to the supplied output directory.
Strict mode can execute the new CLI if the output directory is absent. It validates a staged
handoff before publishing it, then reuses the verified files on later runs.

## Final integration

```powershell
python -m r2r_project integration-check --strict
```

The default check reports missing owners as pending. Invalid submitted files fail immediately.
Strict mode requires both source entry points and can stage missing reports. When a fitting or comparison stage has already
published a valid report it is reused. Archive the B and C output directories together before
a planned replacement. A new CLI with different arguments requires an adapter update.

## Repository and CI

`src/cvss_neural/` is the neural implementation, `src/r2r_project/` orchestrates the
existing tools, `data/processed/` and `artifacts/` are the frozen handoff, and
`config/handoff.sha256` records its fingerprints. Tests live under `tests/`.

The workflow runs on pull requests and main pushes. In GitHub, open **Actions → Project 3
reproducibility → Run workflow**. Leave **strict** off for the current handoff. Enable it
after B and C deliver compatible outputs. The job summary reports pending components.

The model relies on the information available in advisory text. Rare classes, disputed labels,
time shifts and residual clues can affect results. Review the original advisory before assigning
a numeric CVSS score or prioritising remediation.
