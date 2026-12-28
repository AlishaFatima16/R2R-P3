"""Read-only checks for the frozen dataset and team prediction files."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cvss_neural import METRICS
from cvss_neural.config import ROOT, load_config
from cvss_neural.data import parse_vector, sha256_file
from cvss_neural.prepare import apply_mapping, fit_label_mapping, time_split
from cvss_neural.scrub import normalise

SPLITS = ("train", "val", "test")
DATA = Path("data/processed")
FILES = ("MANIFEST.json", "label_spec.json", "prepare_summary.json")
PREDICTED = [f"{metric}_pred" for metric in METRICS]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path: Path) -> dict:
    def unique(items):
        require(len(dict(items)) == len(items), f"{path}: duplicate JSON field")
        return dict(items)

    obj = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(isinstance(obj, dict), f"{path}: expected an object")
    return obj


@dataclass
class Bundle:
    frame: pd.DataFrame
    manifest: dict
    spec: dict
    summary: dict
    predictions: pd.DataFrame
    results: dict
    best: dict
    prediction_hash: str

    @property
    def test_ids(self):
        return set(self.frame.loc[self.frame.split == "test", "group_id"])


def strings(frame, names):
    require(frame.columns.is_unique, "Duplicate column names")
    missing = set(names) - set(frame)
    require(not missing, f"Missing columns: {sorted(missing)}")
    for name in names:
        col = frame[name]
        require(
            col.notna().all() and col.map(lambda x: isinstance(x, str) and bool(x.strip())).all(),
            f"{name}: expected nonempty strings",
        )


def validate_rows(df, spec, cfg):
    strings(
        df,
        [
            "group_id",
            "record_ids",
            "split",
            "text",
            "text_hash",
            "vector",
            *METRICS,
            *(m + "_raw" for m in METRICS),
        ],
    )
    require(df.index.is_unique, "Duplicate row index")
    require(df.group_id.is_unique, "Duplicate group_id")
    ids = df.record_ids.str.split(",").explode().str.strip()
    require(ids.ne("").all() and ids.is_unique, "Repeated or empty source record ID")
    require(
        "published_at" in df
        and pd.api.types.is_datetime64_any_dtype(df.published_at)
        and df.published_at.notna().all(),
        "Invalid publication timestamps",
    )
    require(set(df.split) == set(SPLITS), "Expected train, val and test")
    p = cfg["prepare"]
    expected = time_split(df, p["train_frac"], p["val_frac"])
    require(df.split.eq(expected).all(), "Chronological split mismatch (date, group_id)")
    normal = df.text.map(normalise)
    require(normal.str.len().gt(0).all(), "Empty normalised text")
    require(normal.is_unique, "Normalised text leakage or duplicate text")
    hashes = normal.map(lambda x: hashlib.sha1(x.encode()).hexdigest())
    require(hashes.eq(df.text_hash).all(), "Stored text hash mismatch")
    require(df.text.str.len().le(p["max_text_chars"]).all(), "Text exceeds configured limit")
    raw = pd.DataFrame([parse_vector(v) for v in df.vector], index=df.index)
    for metric in METRICS:
        require(raw[metric].eq(df[metric + "_raw"]).all(), f"{metric}: raw label mismatch")
    fitted = fit_label_mapping(raw[df.split == "train"], p["merge_into"], p["min_train_count"])
    require(spec == fitted, "Label specification disagrees with training-only mapping")
    require(
        apply_mapping(raw, spec).eq(df[list(METRICS)]).all().all(),
        "Mapped labels disagree with label_spec.json",
    )


def validate_predictions(pred, ids, spec, model, split="test", probabilities=False):
    strings(pred, ["group_id", "split", "model_name", *PREDICTED])
    require(pred.model_name.eq(model).all(), f"Expected model_name={model}")
    require(pred.split.eq(split).all(), f"{model}: expected split={split}")
    require(pred.group_id.is_unique, f"{model}: duplicate group_id")
    seen = set(pred.group_id)
    require(seen == ids, f"{model}: {len(ids - seen)} missing, {len(seen - ids)} unexpected IDs")
    allowed = set()
    for metric in METRICS:
        labels = sorted(spec[metric]["classes"])
        chosen = pred[f"{metric}_pred"]
        require(
            chosen.isin(labels).all(), f"{model}: unknown {metric} prediction, expected {labels}"
        )
        cols = [f"{metric}_prob_{label}" for label in labels]
        allowed.update(cols)
        if not probabilities and not set(cols).intersection(pred):
            continue
        require(set(cols) <= set(pred), f"{model}: incomplete {metric} probabilities")
        for name in cols:
            dtype = pred[name].dtype
            require(
                pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype),
                f"{name}: expected numeric probabilities",
            )
        values = pred[cols].to_numpy(dtype=float, na_value=np.nan)
        require(
            np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all(),
            f"{model}: invalid {metric} probabilities",
        )
        require(
            np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-5),
            f"{model}: {metric} probabilities must sum to one",
        )
        if probabilities:
            require(
                chosen.eq(np.array(labels)[values.argmax(axis=1)]).all(),
                f"{model}: {metric} prediction disagrees with argmax",
            )
    extras = set(pred) - allowed - set(PREDICTED) - {"group_id", "model_name", "split"}
    require(not extras, f"{model}: unsupported columns {sorted(extras)}")


def verify_results(metrics, best, manifest, spec):
    """Cross-check published summaries internally without scoring test labels again."""
    for key, value in metrics["dataset"].items():
        require(value == manifest[key], f"Results dataset mismatch: {key}")
    for key in ("dataset_sha256", "snapshot_sha256", "rows", "split_rows"):
        require(key in metrics["dataset"], f"Missing dataset lineage: {key}")
    require(metrics["params"] == best["params"], "Tuning parameters disagree")
    require(
        best["trials"] >= best["pruned"] >= 0 and metrics["best_epoch"] >= 1,
        "Invalid trial or epoch counts",
    )
    for track in ("model", "majority_baseline"):
        for section, split in (("validation", "val"), ("test", "test")):
            report = metrics[track][section]
            n = manifest["split_rows"][split]
            require(n == report["n"], f"{track}: wrong {section} population")
            exact = report["exact_vector_match"]
            require(
                0 <= exact <= 1 and math.isclose(exact * n, round(exact * n), abs_tol=1e-7),
                "Invalid exact vector count",
            )
            per = report["per_metric"]
            require(set(per) == set(METRICS), "Missing metric report")
            for metric in METRICS:
                item = per[metric]
                cm = item["confusion_matrix"]
                labels = sorted(spec[metric]["classes"])
                matrix = np.asarray(cm["matrix"])
                require(
                    cm["labels"] == labels
                    and matrix.shape == (len(labels), len(labels))
                    and matrix.dtype.kind in "iu"
                    and matrix.min() >= 0
                    and matrix.sum() == n,
                    f"{track}: invalid {metric} class coverage",
                )
                require(math.isclose(item["accuracy"], matrix.trace() / n), "Accuracy mismatch")
                for i, label in enumerate(labels):
                    details = item["per_class"][label]
                    require(details["support"] == matrix[i].sum(), f"{metric}: support mismatch")
                    for stat in ("precision", "recall", "f1"):
                        require(0 <= details[stat] <= 1, f"{metric}: invalid per-class {stat}")
                for field in ("macro_f1", "balanced_accuracy", "accuracy"):
                    require(0 <= item[field] <= 1, f"Invalid {metric} {field}")
            for field in ("macro_f1", "accuracy"):
                mean = sum(item[field] for item in per.values()) / len(METRICS)
                require(math.isclose(mean, report["mean_" + field]), f"Invalid mean {field}")
    require(
        math.isclose(
            metrics["model"]["validation"]["mean_macro_f1"], best["val_macro_f1_mean"], abs_tol=1e-6
        ),
        "Validation result mismatch",
    )


def check_archive(root: Path):
    """Line endings vary by Git checkout. Hash text as LF, Parquet as raw bytes."""
    rows = (root / "config/handoff.sha256").read_text(encoding="utf8").splitlines()
    require(rows, "Empty frozen-input checksum list")
    required = {
        "artifacts/predictions_mlp_test.parquet",
        "artifacts/metrics_test.json",
        "config/neural.toml",
        "artifacts/best_params.json",
        "artifacts/training_history.csv",
        *[(DATA / name).as_posix() for name in FILES],
    }
    require(
        len(rows) == len(required) and {r.partition("  ")[2] for r in rows} == required,
        "Incomplete handoff checksum index",
    )
    for line in rows:
        expected, name = line.split("  ", 1)
        path = root / name
        require(path.resolve().is_relative_to(root.resolve()), "Invalid handoff path")
        data = path.read_bytes()
        if path.suffix != ".parquet":
            data = data.replace(b"\r\n", b"\n")
        require(
            hashlib.sha256(data).hexdigest() == expected, f"{name}: frozen input checksum mismatch"
        )


def validate(root=ROOT):
    data, artifacts = root / DATA, root / "artifacts"
    cfg = load_config(root / "config/neural.toml")
    manifest, spec, summary = [read_json(data / name) for name in FILES]
    for name, item in zip(FILES, (manifest, spec, summary), strict=True):
        require(read_json(artifacts / name) == item, f"Handoff metadata mismatch: {name}")
    require(manifest["dataset"] == "cvss_v1.parquet", "Unexpected dataset filename")
    for path in (data / manifest["dataset"], artifacts / manifest["dataset"]):
        require(sha256_file(path) == manifest["dataset_sha256"], f"{path}: SHA-256 mismatch")
    for field in ("sha256", "url", "downloaded"):
        require(
            manifest["snapshot_" + field] == cfg["snapshot"][field], f"Snapshot {field} mismatch"
        )
    require(manifest["prepare_settings"] == cfg["prepare"], "Preparation settings differ")
    df = pd.read_parquet(data / manifest["dataset"])
    validate_rows(df, spec, cfg)
    counts = df.split.value_counts().to_dict()
    dates = {
        s: [str(block.published_at.min().date()), str(block.published_at.max().date())]
        for s, block in df.groupby("split")
    }
    for item in (manifest, summary):
        require(item["rows"] == len(df) and item["split_rows"] == counts, "Split counts mismatch")
    require(summary["split_dates"] == dates, "Split date metadata mismatch")
    source = summary["snapshot"]
    require(
        source["read"] == sum(source[k] for k in ("rejected", "withdrawn", "no_v3", "with_v3"))
        and source["rejected"] == len(pd.read_csv(data / "rejected.csv")),
        "Intake counts mismatch",
    )
    require(
        summary["groups_with_v3"]
        == len(df) + summary["empty_text_dropped"] + summary["duplicate_text_dropped"],
        "Group accounting mismatch",
    )
    require(
        summary["alias"]["groups"] == sum(summary["alias"]["size_histogram"].values())
        and sum(int(size) * n for size, n in summary["alias"]["size_histogram"].items())
        == source["read"] - source["rejected"] - source["withdrawn"],
        "Alias histogram mismatch",
    )
    metrics = read_json(artifacts / "metrics_test.json")
    best = read_json(artifacts / "best_params.json")
    verify_results(metrics, best, manifest, spec)
    history = pd.read_csv(artifacts / "training_history.csv")
    require(
        list(history.epoch) == list(range(1, len(history) + 1))
        and history.epoch.iloc[history.val_macro_f1_mean.argmax()] == metrics["best_epoch"],
        "Selected epoch disagrees with validation history",
    )
    require(best["trials"] == cfg["tune"]["n_trials"], "Trial count differs from neural.toml")
    path = artifacts / "predictions_mlp_test.parquet"
    pred = pd.read_parquet(path)
    bundle = Bundle(df, manifest, spec, summary, pred, metrics, best, sha256_file(path))
    validate_predictions(pred, bundle.test_ids, spec, "mlp", probabilities=True)
    check_archive(root)
    return bundle
