"""Majority and TF-IDF + logistic regression baselines with CVSS 3.1 scores.

    python -m cvss_baselines --tune     choose settings on train + validation
    python -m cvss_baselines            fit on train, predict test, write outputs/baselines/
"""

from __future__ import annotations

import argparse
import json
import tomllib
import warnings
from pathlib import Path

from cvss_neural.config import DATA_DIR, ROOT

CONFIG = ROOT / "config" / "baselines.toml"
PARAMS = ROOT / "config" / "baseline_params.json"
TUNING = ROOT / "outputs" / "baseline_tuning" / "validation_scores.csv"
OUTPUT = ROOT / "outputs" / "baselines"


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m cvss_baselines",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--data-dir", type=Path, default=DATA_DIR, help="prepared dataset folder")
    p.add_argument("--output-dir", type=Path, default=OUTPUT, help="package folder to replace")
    p.add_argument("--tune", action="store_true", help="choose settings and stop (no test data)")
    p.add_argument("--mlflow", action="store_true", help="also log the run to the local MLflow store")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    # Raised inside scikit-learn 1.10 by the shared metric functions. It does not affect results.
    warnings.filterwarnings("ignore", message="The default value of `average`")
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    if args.tune:
        from . import tuning

        params, table = tuning.run(cfg, args.data_dir)
        TUNING.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(TUNING, index=False, lineterminator="\n", float_format="%.6f")
        PARAMS.write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8", newline="\n")
        if args.mlflow:
            from . import tracking

            tracking.log_tuning(cfg, params, table)
        print(f"validation mean macro-F1 {params['val_mean_macro_f1']:.4f} -> {PARAMS}")
        return 0

    from . import output

    params = json.loads(PARAMS.read_text(encoding="utf-8"))
    report = output.build(cfg, params, args.data_dir, args.output_dir)
    if args.mlflow:
        from . import tracking

        tracking.log_final(cfg, params, report, args.output_dir)
    for name, result in report["models"].items():
        print(
            f"{name}: mean macro-F1 {result['mean_macro_f1']:.4f}, "
            f"exact vector {result['exact_vector_match']:.4f}, "
            f"score coverage {result['coverage']:.4f}, mean width {result['mean_width']:.4f}"
        )
    return 0
