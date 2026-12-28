"""Command line.

    python -m cvss_neural prepare       snapshot -> data/processed/ (dataset, manifest, label spec)
    python -m cvss_neural tune          Optuna on train/val, every trial logged to MLflow
    python -m cvss_neural final         best params -> final model, single test evaluation, registry
    python -m cvss_neural predict TEXT  predictions from the registered model
    python -m cvss_neural all           prepare + tune + final
"""

from __future__ import annotations

import argparse

from .config import DATA_DIR, load_config, resolve


def cmd_prepare(cfg: dict) -> None:
    from .data import verify_snapshot
    from .prepare import build_dataset, write_outputs

    snap = resolve(cfg["snapshot"]["path"])
    verify_snapshot(snap, cfg["snapshot"]["sha256"])
    df, spec, summary, rejects = build_dataset(snap, cfg)
    m = write_outputs(df, spec, summary, rejects, DATA_DIR, cfg["snapshot"]["sha256"], cfg)
    print(f"dataset: {m['rows']} groups {m['split_rows']}, {len(rejects)} rejected records -> {DATA_DIR}")


def cmd_predict(cfg: dict, text: str) -> None:
    import mlflow
    import pandas as pd

    from .tracking import setup

    setup(cfg)
    model = mlflow.pyfunc.load_model(f"models:/{cfg['mlflow']['registered_model']}/latest")
    out = model.predict(pd.DataFrame({"text": [text]})).iloc[0]
    for m in ("AV", "AC", "PR", "UI", "S", "C", "I", "A"):
        print(f"{m:>2}: {out[f'{m}_pred']:<6} (confidence {out[f'{m}_confidence']:.2f})")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="cvss_neural")
    ap.add_argument("command", choices=["prepare", "tune", "final", "predict", "all"])
    ap.add_argument("text", nargs="?", help="advisory text for `predict`")
    ap.add_argument("--trials", type=int, default=None, help="override the number of Optuna trials")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.command in ("prepare", "all"):
        cmd_prepare(cfg)
    if args.command in ("tune", "final", "all"):
        from .tracking import setup
        setup(cfg)
    if args.command in ("tune", "all"):
        from .tune import run_tuning
        run_tuning(cfg, args.trials)
    if args.command in ("final", "all"):
        from .final import run_final
        run_final(cfg)
    if args.command == "predict":
        if not args.text:
            ap.error("predict needs the advisory text in quotes")
        cmd_predict(cfg, args.text)
