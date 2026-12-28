# Project 3 · Predicting CVSS v3 Metrics from Advisory Text

Can a model predict the eight CVSS v3 base metrics from the title and description of
an OSV PyPI advisory? The pipeline groups aliases, removes label clues, splits by
publication time, fits TF-IDF on training text, and predicts AV, AC, PR, UI, S, C, I and A.
The task supports advisory triage and human review.

[Neural track technical guide](docs/NEURAL_TRACK.md) · [Model card](MODEL_CARD.md) ·
[Data provenance](docs/DATA_PROVENANCE.md)

**Live dashboard:** https://alishafatima16.github.io/R2R-P3/

| Test result on 924 unseen advisories | Mean macro-F1 | All eight metrics right |
|---|---:|---:|
| PyTorch neural network | 0.619 | 17.4% |
| Logistic regression | 0.624 | 15.4% |
| Always guess the common answer | 0.310 | 0.1% |

The two models are close: logistic regression is slightly higher on macro-F1, and the network gets all
eight metrics right more often. A person should confirm every prediction.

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
`requirements.txt` lists the same versions for a plain `pip install -r requirements.txt`.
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
| `integration-check --auto` | Automatically select strict verification when both team entry points exist |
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

The majority reference comes from Alisha’s neural track. Check the latest Actions summary for the
Member B logistic regression and Member C comparison status. Exact match uses the mapped classes, including `AV=L+P`.
See the [saved per-class reports](artifacts/results.md). The committed package includes the
processed data, predictions and metrics. Live inference requires local registered weights.
The public GitHub release list was empty when this handoff was checked.

## Demo sequence

1. Run `python -m r2r_project demo`. Point to the verified dataset fingerprint, the held-out
   dates, the class merge and the eight saved predictions.
2. Explain the independent majority reference. Run `python -m r2r_project evaluate` to check C’s reference reports.
   The team comparison also requires B’s validated baseline files.
3. Show the [training history](artifacts/training_history.csv) and saved MLflow run ID.
   A clean clone has neither a local registry nor a database. With a local study, inspect
   `python -m r2r_project mlflow --run tuning`. A validation trial has no final weights.
4. For a live CPU example without a registry, use `python -m r2r_project demo --smoke`.
   Only the synthetic text enters the one-epoch smoke path.

## Team and handoffs

| Owner | Scope | At integration review |
|---|---|---|
| Alisha | OSV snapshot, grouping, scrubbing, splits, neural training, Optuna, independent majority reference and MLflow | Frozen handoff verified |
| MuhammadSubhan404x · Member B | Majority and TF-IDF logistic regression, CVSS 3.1 scores and ranges | [Baselines and scoring](docs/BASELINES.md) delivered |
| Member C | Model comparison, class-wise reports, qualitative errors and R2R seed cohort | [Reference evaluation](evaluation/README.md) merged in PR #1 |
| Muhammad Talha Tahir · Member D | Repository entry points, CI, replay, provenance, model card, demo and handoff validation | Implemented |

The following interfaces define the adapters for B and C. Changes to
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

Include `dataset_sha256`, `split` set to `test`, `rows` and `prediction_sha256` in
`baseline.json`. Map each model ID to the SHA-256 digest of its Parquet bytes.
Support `--help` without side effects. Write to the supplied output directory.
If no saved results exist, the automatic check runs B's CLI and validates its outputs.

**Member C.** The [evaluation guide](evaluation/README.md) describes the independent
reference models and the original seed join. The project checks the committed reports
for 924 held-out groups and 232 groups in the R2R subset. It uses the frozen membership
in `evaluation/reports/seed_matches.csv`. The reference models are separate from B's
submission. Once B supplies valid predictions, the adapter calls C's evaluator for
both slices in a temporary directory and checks the full-set results against A and B.
C's published reports stay unchanged. The original export is needed for C's separate
raw membership tests, outside the normal CI job.

## Final integration

GitHub Actions selects the mode automatically for each pull request and push to main.
For a local run, use `python -m r2r_project integration-check --auto`.
When both `src/cvss_baselines/__main__.py` and `evaluation/evaluate.py`
are present, this selects the same checks as the explicit strict command below.
A missing owner leaves the team status pending. A broken handoff or removal of a
previously present entry point fails the CI check. The baseline may run before C arrives.

```powershell
python -m r2r_project integration-check --strict
```

The default check reports missing owners as pending. Invalid submitted files fail immediately.
Strict mode requires both source entry points and can stage missing baseline files. Archive B's outputs before a planned replacement. A new CLI with different arguments requires an adapter update.

## Repository and CI

`src/cvss_neural/` is the neural implementation, `src/r2r_project/` orchestrates the
existing tools, `data/processed/` and `artifacts/` are the frozen handoff, and
`config/handoff.sha256` records its fingerprints. Tests live under `tests/`.

Open **Actions → Project 3 reproducibility** to see the latest summary on Linux and Windows.
A green job with **PENDING TEAM COMPONENTS** confirms only the available handoffs.
Look for **FULL INTEGRATION PASSED** on both systems. No manual trigger is needed
for a normal merge. The optional **Run workflow** button can force strict verification
early, which will fail if either entry point is missing.

The model relies on the information available in advisory text. Rare classes, disputed labels,
time shifts and residual clues can affect results. Review the original advisory before assigning
a numeric CVSS score or prioritising remediation.

## Web dashboard

Live at https://alishafatima16.github.io/R2R-P3/. Its screens are **Queue**, **Assess new** and
**How it works**. `web/index.html` is a triage queue: it ranks advisories by estimated severity, imports OSV JSON
records (invalid ones are skipped and counted) and exports CSV. It is a self-contained page: open it by double-click, or host the `web` folder on any
static host. The trained network runs in the browser, so typed text is not sent anywhere.
To rebuild it after retraining:

```powershell
python -m cvss_neural final
python web/build_ui.py
```

To change only the look (edit `web/template.html`), rebuild from the data already inside the page.
This needs no trained model and leaves the network, scores and results untouched:

```powershell
python web/build_ui.py --reuse
```

The page uses Geist and Geist Mono (SIL Open Font License, see `web/fonts/OFL.txt`), embedded in the
file, so it still works offline.
