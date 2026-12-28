# Model card · Project 3 neural track

## Intended use

Assist analysts reviewing OSV PyPI advisory text. Supply a title and description. The
model returns classes for attack vector, attack complexity, privileges required, user
interaction, scope, confidentiality, integrity and availability. Use the outputs for
human review and treat softmax probabilities as model scores.

## Architecture and training

Alisha’s pipeline groups linked advisory IDs, scrubs explicit CVSS clues, and fits
unigram/bigram TF-IDF on the training text. A shared ReLU/dropout layer feeds eight
classification heads with inverse-frequency-weighted cross-entropy. AdamW trains
the network. Optuna selected parameters on the validation split and early stopping
used validation mean macro-F1. The calibration quality of the scores is unmeasured.

The [frozen dataset](docs/DATA_PROVENANCE.md) includes 6,159 groups. The chronological
split contains 4,311 train, 924 validation and 924 test groups. Seed 42 was
configured for fitting and tuning. The committed parameter search ran 20 trials.

The shared layer has 128 units, with dropout 0.387 and at most 50,000 features. The class-weighted heads share an AdamW optimiser.

## Saved evaluation

| Test model | Mean macro-F1 | Exact mapped vector match |
|---|---:|---:|
| MLP | 0.6193 | 0.1742 |
| Training-majority reference | 0.3096 | 0.0011 |

These values are from the [saved neural results](artifacts/metrics_test.json). Per-metric
balanced accuracy, class-level support and confusion matrices are recorded there.
See [BASELINES](docs/BASELINES.md) and the [evaluation reports](evaluation/README.md) for the comparison and R2R results.

## Limitations and responsible use

- Test disclosures are newer than the fit period. Performance on other ecosystems,
  new advisory formats or future periods is uncertain.
- Rare classes receive much lower recall than common classes. Some alias groups contain
  conflicting published vectors. A pattern-based scrub cannot remove every label clue.
- `AV=L+P` means either Local or Physical. Exact-vector match uses this merged label.
  Report a base-score range if the underlying metrics are ambiguous.
- Text alone can omit the conditions needed for scoring. Check the advisory and the
  affected software context before deciding on severity or remediation.

Run `python -m r2r_project demo` to verify and replay the saved experiment. Optional
training and registration use a named isolated run as described in the [README](README.md).
