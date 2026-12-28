"""Run contract checks on actual R2R vectors, never report them as model results."""
import json
import os
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate import METRICS, canonical, compare, read_rows, seed_ids, write_table


class TestRealVectors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        default = Path(__file__).resolve().parents[2] / "R2R-P2/data/r2r_export"
        root = Path(os.environ.get("R2R_EXPORT", default))
        if not root.is_dir():
            raise FileNotFoundError("Set R2R_EXPORT to the R2R-P2 data/r2r_export directory")
        cls.seeds = set(Path(__file__).with_name("r2r_seeds.txt").read_text().splitlines())
        cls.rows = {}
        cls.published = {}
        for file in sorted((root / "packages").glob("*.json")):
            data = json.loads(file.read_bytes())
            if data["is_sample"]:
                raise ValueError("Only full exports are accepted")
            for record in data["advisories"]:
                vector = record.get("vector") or ""
                if not vector.startswith(("CVSS:3.0/", "CVSS:3.1/")) or not record["summary"]:
                    continue
                labels = dict(part.split(":") for part in vector.split("/")[1:])
                if set(METRICS).issubset(labels):
                    cls.published.setdefault(record["id"], record["published"])
                    cls.rows.setdefault(record["id"], {
                        **{m: labels[m] for m in METRICS}, "packages": file.stem,
                        "text": record["summary"],
                    })
        print(f"Checked {len(cls.rows)} unique R2R v3 IDs")
        if not cls.rows:
            raise ValueError("No real v3 records")

    def test_seed_membership(self):
        self.assertEqual(len(self.seeds), 120)
        self.assertEqual(seed_ids(self.rows, self.seeds), set(self.rows))
        self.assertEqual({canonical(s) for s in self.seeds}, self.seeds)

    def test_round_trip_and_duplicate_detection(self):
        rows = [dict(group_id=g, **row) for g, row in self.rows.items()]
        with TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "reference.csv"
            write_table(csv_path, rows, list(rows[0]))
            self.assertEqual(read_rows(csv_path, truth=True), self.rows)
            write_table(csv_path, rows + rows[:1], list(rows[0]))
            with self.assertRaises(ValueError):
                read_rows(csv_path, truth=True)

    def test_identity_and_group_alignment(self):
        result = compare(self.rows, {"identity": dict(reversed(list(self.rows.items())))})
        self.assertEqual(result["summary"][0]["exact_vector_match"], 1.0)
        self.assertEqual(len(result["metrics"]), 8)
        for metric in result["metrics"]:
            self.assertEqual(metric["macro_f1"], 1.0)
            self.assertEqual(metric["balanced_accuracy"], 1.0)
        self.assertEqual(sum(r["count"] for r in result["confusion"]), 8 * len(self.rows))
        with self.assertRaises(ValueError):
            compare(self.rows, {"incomplete": dict(list(self.rows.items())[1:])})

    def test_nonzero_errors_from_real_history(self):
        before = [r for g, r in self.rows.items() if self.published[g] < "2024-01-01"]
        after = {g: r for g, r in self.rows.items() if self.published[g] >= "2024-01-01"}
        modes = {m: Counter(r[m] for r in before).most_common(1)[0][0] for m in METRICS}
        result = compare(after, {"prior_mode": dict.fromkeys(after, modes)})
        matches = sum(all(r[m] == modes[m] for m in METRICS) for r in after.values())
        self.assertLess(matches, len(after))
        self.assertEqual(result["summary"][0]["exact_matches"], matches)
        for row in result["metrics"]:
            m = row["metric"]
            counts = Counter(r[m] for r in after.values())
            hits = counts[modes[m]]
            expected = 2 * hits / (hits + len(after)) / len(set(counts) | {modes[m]})
            self.assertAlmostEqual(row["macro_f1"], expected)
            self.assertAlmostEqual(row["balanced_accuracy"], int(hits > 0) / len(counts))


if __name__ == "__main__":
    unittest.main()
