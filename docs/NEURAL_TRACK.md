> This is the original neural-track guide. Its preparation, tuning and final commands write to the checkout. For isolated runs, use the [project commands](../README.md#targets).

# Project 3 (neural track): predicting CVSS v3 metrics from advisory text

**Can a neural network read a PyPI security advisory and tell how it can be exploited?**
Given only an advisory's title and description, this model predicts the eight CVSS v3 base
metrics: attack vector (AV), attack complexity (AC), privileges required (PR), user interaction
(UI), scope (S) and the confidentiality, integrity and availability impacts (C, I, A).

Why it matters: new advisories often arrive without a score, and triage teams need a first
estimate fast. It continues R2R (Project 1), whose advisories come from the same OSV database.

Built with **PyTorch** (model), **Optuna** (tuning) and **MLflow** (experiment tracking and model
registry).

## Results (test set: the newest 924 advisories, evaluated once)

| Metric | MLP macro-F1 | Majority-class baseline | Gain |
|---|---|---|---|
| AV attack vector | 0.580 | 0.298 | +0.283 |
| AC attack complexity | 0.611 | 0.438 | +0.172 |
| PR privileges required | 0.558 | 0.248 | +0.310 |
| UI user interaction | 0.717 | 0.436 | +0.281 |
| S scope | 0.672 | 0.457 | +0.215 |
| C confidentiality | 0.624 | 0.206 | +0.417 |
| I integrity | 0.622 | 0.208 | +0.415 |
| A availability | 0.570 | 0.186 | +0.384 |
| **Mean** | **0.619** | 0.310 | **+0.310** |

All eight vector components are right for 17.4% of test advisories (baseline 0.1%).

What this means:
* **The text carries real signal for every metric.** The model roughly doubles the baseline's
  mean macro-F1. The impact metrics (C, I, A) gain the most (+0.38 to +0.42).
* **Rare classes remain hard.** Recall is 0.11 for AV = adjacent (9 test examples), 0.12 for
  PR = high (26) and 0.27 for AC = high. Full per-class recall is in
  [`artifacts/results.md`](../artifacts/results.md).
* **Tuning helps little.** Optuna's best validation macro-F1 is 0.649, and test macro-F1 is
  0.619. An earlier run with untuned defaults on the unredacted text scored 0.615, so the gain
  from tuning is within noise.
* **Accuracy is reported but isn't the main metric.** Classes are imbalanced, so accuracy
  flatters a model that predicts the common class. Macro-F1 gives every class equal weight.

The baseline predicts each metric's most frequent training class. A TF-IDF + logistic
regression comparison is part of the team's separate P3 evaluation.

## Original neural workflow

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -e ".[dev]"
python -m pytest                  # 22 tests, about 30 s
python -m cvss_neural tune        # Optuna, 20 trials, about 4-10 min on a laptop CPU
python -m cvss_neural final       # final model, single test evaluation, registry
python -m cvss_neural predict "Path traversal in the upload handler lets a remote attacker read any file"
mlflow ui --backend-store-uri sqlite:///mlflow.db     # then open http://127.0.0.1:5000
```

`tune` and `final` only need the committed dataset (`data/processed/`). To rebuild the dataset
from the raw snapshot, put `osv_pypi_all.zip` in `data/raw/` and run
`python -m cvss_neural prepare`. The file is checked against the sha256 in `config/neural.toml`,
and the expected preparation lineage is recorded in [Data provenance](DATA_PROVENANCE.md).

No API keys or credentials are needed anywhere. MLflow writes to a local SQLite file, and
MLflow's usage telemetry is switched off.

## Data

| | |
|---|---|
| Source | OSV PyPI database dump, downloaded 2026-12-20, sha256 `ff72288e…fddaa` (CC-BY 4.0) |
| Records | 27,371 read, 0 rejected, 648 withdrawn, 10,101 with a CVSS v3 vector |
| Alias groups | 19,490 (largest 9 records); 6,169 with a v3 vector |
| After cleaning | **6,159 advisories**: 10 duplicate texts removed |
| Split (by date) | train 4,311 (2016-06 to 2026-04), validation 924 (2026-04 to 2026-07), test 924 (2026-07 to 2026-12) |

### Leakage controls
1. **Transitive alias grouping (union-find).** One vulnerability can have PYSEC, GHSA and CVE
   records that point at each other. If A links B and B links C, all three are one group, even
   when B has no vector. Every group is one row, so the same issue can't appear in both train
   and test. 333 groups had records with different vectors; the majority vector wins, and ties
   go to the record with the smallest id.
2. **Text scrubbing.** Some advisories quote their own answer: `CVSS:3.1/AV:N/...`, "Base Score
   9.8", "Attack Vector: Network", "High severity". These are removed (276 texts changed, including the redaction below);
   version numbers are kept. Tests check both.
   Credential-shaped strings that some exploit write-ups paste (cloud keys, private keys,
   tokens, `user:password@` URLs) are redacted too, so the dataset never republishes them.
3. **Duplicate text removed:** texts that are identical after normalisation, earliest kept.
4. **Time-ordered split.** Training uses only advisories published before every validation and
   test advisory, as a real deployment would.
5. **Everything is fitted on training data only:** the TF-IDF vocabulary, class weights and
   rare-class merging.
6. **The test set is loaded by one module only (`final.py`) and scored once.** Tuning asks for
   train and validation only, and a test checks this.

### Rare classes (an honest strategy)
A class with fewer than **50 training examples** is merged into a neighbour fixed in advance in
`config/neural.toml`. The decision uses training counts only.
* **Result on this data:** only AV = physical (9 training examples) was merged, into local,
  giving the class `L+P`.
* **Too small to learn well, but kept:** AV = adjacent (59) and PR = high (203) passed the
  threshold and stay separate. Their low recall is reported, not hidden.
* **Where the decisions are recorded:** `label_spec.json`, with each merged class's members and
  training counts, so a CVSS score can be given as a range wherever a merged class is
  predicted. An exact score would claim information the model doesn't output.

### Split note
About 55% of OSV PyPI advisories are dated 2026, so validation and test both fall in 2026,
while most training data is older. The test therefore also measures how well the model holds up
when the advisory mix shifts.

## Model

```
advisory text ──► TF-IDF (1-2 grams, fitted on train) ──► Linear(n_features → hidden) ─► ReLU ─► Dropout
                                                                 │ shared representation
                    ┌─────────┬─────────┬────────┬───────┬───────┼───────┬───────┬───────┐
                    AV head  AC head  PR head  UI head  S head  C head  I head  A head   (8 softmax outputs)
```

* **Loss:** the sum of 8 class-weighted cross-entropies (inverse frequency, capped at 10), so
  rare classes count.
* **Training:** AdamW, mini-batches of 64, early stopping on mean validation macro-F1
  (patience 5), with the best epoch's weights restored.
* **Validation:** always in `model.eval()` (dropout off) under `torch.no_grad()`, and the mode
  is restored afterwards. A test checks all three.
* **Reproducibility:** fixed seeds for Python, NumPy and PyTorch, and a seeded shuffle. A test
  confirms two runs give identical histories.

**Why this architecture.** It's the smallest network that tests the idea behind the project:
one shared hidden layer learns text features useful for all eight metrics at once (multi-task
learning), and each metric gets its own output head. It uses the same input as a TF-IDF +
logistic regression baseline, so any difference comes from the shared layer and joint
training. A transformer would need a GPU budget and a model download, and would be hard to
justify with about 4,300 training texts.

## Tuning (Optuna) and tracking (MLflow)

* **Optuna:** TPE sampler (seeded), 20 trials, median pruner (stops a trial whose validation
  score is below the median of earlier trials at the same epoch). Search space: hidden size
  {64, 128, 256}, dropout 0.2–0.6, learning rate 3e-4–3e-3, weight decay 1e-4–1e-1, vocabulary
  {10k, 30k, 50k}.
* **Best:** hidden 128, dropout 0.39, learning rate 2.9e-3, weight decay 0.0013, vocabulary 50k
  (validation macro-F1 0.649; 3 of 20 trials pruned).
* **MLflow, experiment `p3-cvss-neural`:**

| Run | Tag `role` | Logged |
|---|---|---|
| `optuna-study` (parent) | `optuna_study` | trial count, dataset hash, best parameters, best score, pruned count |
| `trial-N` (nested) | `optuna_trial` | parameters; per-epoch `train_loss`, `val_loss`, `val_macro_f1_mean`, `val_macro_f1_<metric>`; pruned trials end as KILLED |
| `final` | `final` | parameters, dataset/snapshot hashes, git commit; per-epoch training metrics; validation, test and baseline metrics; figures; `metrics_test.json`, `label_spec.json`, `MANIFEST.json`; **the model** |

The final model is logged as an MLflow **pyfunc** (TF-IDF vectoriser and network together, so
it takes raw text) and **registered as `cvss-mlp`**. `python -m cvss_neural predict` loads it
from the registry.

## Tests (`python -m pytest`, 22 tests)

| File | What it proves |
|---|---|
| `test_ingest.py` | transitive alias chain through a record without a vector; malformed records rejected with a reason, not fatal; withdrawn records counted; checksum errors; vector parsing |
| `test_scrub.py` | scores, vectors, metric tables and severity words removed; versions and prose kept; duplicate detection |
| `test_prepare.py` | rerun gives an identical file; no group or text in two splits; split is time-ordered; rare-class merging decided from training labels only; vector conflicts resolved by majority |
| `test_model.py` | output shape per head; one batch can be overfitted; `evaluate()` runs in eval mode with no gradients and restores the mode; class weights; training learns and is reproducible |
| `test_tracking.py` | a 2-epoch MLflow run logs parameters, per-epoch metrics and a registered model that predicts from text; tuning never loads the test split and logs nested trial runs |
| `test_metrics.py` | metrics and confusion matrix by hand; majority baseline; exact-vector match |

## Marking checklist

| Requirement / common mistake | Where |
|---|---|
| Train and tune a PyTorch model | `model.py`, `train.py`, `tune.py` (Optuna) |
| `model.eval()` during validation | `train.evaluate()`; `test_evaluate_uses_eval_mode_and_no_grad_and_restores_mode` |
| `torch.no_grad()` for inference | `train.evaluate()`, pyfunc `predict` |
| MLflow parameters, metrics **and** final model | `tune.py`, `final.py`, `tracking.py`; `test_two_epoch_run_logs_params_metrics_and_model` |
| No data leakage | alias groups, scrubbing, time split, train-only fitting, test scored once |
| Reproducible | pinned snapshot hash, seeds, deterministic dataset build |
| Bad records don't crash; reruns don't duplicate | `data.py` rejects; atomic, deterministic writes |
| No secrets | none needed; `.env` gitignored |

## Handover package (`artifacts/`)

| File | Contents |
|---|---|
| `cvss_v1.parquet` | dataset: `group_id`, `record_ids`, `published_at`, `split`, `text`, `text_hash`, `vector`, the 8 metric labels (merged) and `<metric>_raw` (original values) |
| `MANIFEST.json` | snapshot URL, date and sha256; dataset sha256; rows per split; settings |
| `label_spec.json` | classes per metric, merge decisions, training counts |
| `predictions_mlp_test.parquet` | `group_id`, `split`, `model_name`, `<metric>_pred`, `<metric>_prob_<class>` |
| `metrics_test.json`, `results.md` | all validation, test and baseline metrics |
| `figures/` | training curves, test confusion matrices |
| `best_params.json`, `training_history.csv` | tuning result, per-epoch history of the final model |

## Layout

```
config/neural.toml          snapshot hash, split, merge rules, training and tuning settings
data/processed/             the prepared dataset (committed, checksummed)
data/raw/                   snapshot ZIP (obtain the pinned bytes from the team)
src/cvss_neural/
  data.py  alias.py  scrub.py  prepare.py     dataset construction
  features.py  model.py  train.py  metrics.py learning and evaluation
  tune.py  final.py  tracking.py  figures.py  Optuna, final run, MLflow, figures
  cli.py                                      entry point (python -m cvss_neural ...)
tests/                      22 tests on tiny synthetic data
artifacts/                  handover package
```

## Limitations
* Text only: no package metadata, no code.
* The test period (2026-H2) is a different era from most training data, so absolute scores
  depend on how the advisory mix shifts.
* AV = adjacent and PR = high have too few examples to learn: recall about 0.1, reported as-is.
* Ground truth is whatever vector the advisory database assigned; some vectors are disputed,
  and 333 groups had conflicting vectors.
* The scrubber is pattern-based: natural-language hints such as "remote attacker" stay in the
  text, because they're exactly what the model should learn from.
