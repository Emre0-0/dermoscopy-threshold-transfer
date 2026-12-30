"""Independent checks that only need the aggregate tables and standard library."""

import csv
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1] / "results"


def records(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii", newline="") as f:
        return [
            {
                k: v if k in ("cohort", "arch", "condition", "model") else float(v)
                for k, v in row.items()
            }
            for row in csv.DictReader(f)
        ]


def key(row):
    return row["cohort"], row["arch"]


class PublishedTables(unittest.TestCase):
    def test_paired_contrasts_and_workload(self):
        primary = records("comparisons")
        alternate = records("alternate_targets")
        self.assertEqual(len(primary), 16)
        self.assertEqual(len(alternate), 32)
        base = {key(r): r for r in primary}
        self.assertEqual(len(base), 16)
        self.assertEqual(
            {(key(r), r["pct"]) for r in alternate},
            {(k, p) for k in base for p in (5, 20)},
        )
        for r in primary + alternate:
            self.assertEqual(sum(r[k] for k in ("lower", "higher", "equal")), 1500)
            p = r["positive"] / r["images"]
            for rule in ("source", "local"):
                observed = r[rule + "_flags"]
                identity = r[rule + "_se"] * p + r[rule + "_fpr"] * (1 - p)
                self.assertAlmostEqual(observed, identity, places=7)
                self.assertLessEqual(r[rule + "_se"], observed / p + 1e-7)
            for ref in ("source", "random"):
                self.assertAlmostEqual(
                    r["delta_" + ref], r["local_se"] - r[ref + "_se"]
                )
                self.assertLessEqual(r[ref + "_lo"], r[ref + "_hi"])
            self.assertEqual(r["source_se"], base[key(r)]["source_se"])
            self.assertEqual(r["source_flags"], base[key(r)]["source_flags"])

    def test_patient_endpoints(self):
        fixed = {key(r): r for r in records("patient_budget")}
        held = records("heldout_patients")
        self.assertEqual(len(held), 10)
        self.assertEqual(len(fixed), 10)
        for r in held:
            f = fixed[key(r)]
            self.assertEqual(f["selected"], f["images"] // 10)
            self.assertEqual(f["mel_patients"], r["mel_patients"])
            self.assertEqual(f["patients"], r["patients"])
            self.assertLessEqual(f["max_patients"], min(f["patients"], f["selected"]))
            self.assertAlmostEqual(
                f["all_patients_pct"] - f["uniform_pct"], f["difference_pp"]
            )
            self.assertAlmostEqual(f["any_pct"] - f["hit_pct"], f["gap_pp"])
            self.assertAlmostEqual(r["held_any"] - r["held_hit"], r["held_gap"])
            self.assertAlmostEqual(
                r["held_hit"] - f["hit_pct"], r["held_hit_minus_fixed"]
            )
            self.assertAlmostEqual(
                r["held_all"] - f["all_patients_pct"], r["held_all_minus_fixed"]
            )
            for prefix in ("held", "source"):
                self.assertLessEqual(r[prefix + "_hit"], r[prefix + "_any"])

    def test_shared_misses_and_controls(self):
        rows = records("shared_misses")
        self.assertEqual(len(rows), 4)
        base = {key(r): r for r in records("comparisons")}
        for r in rows:
            self.assertAlmostEqual(r["local_miss"] - r["source_miss"], r["miss_change"])
            for policy in ["source", "local"]:
                self.assertLessEqual(
                    r[policy + "_miss"] + base[key(r)][policy + "_se"], 100.000001
                )
        controls = records("calibration_pool")
        self.assertEqual(len(controls), 10)
        for r in controls:
            b = base["ISIC 2020", r["model"]]
            self.assertAlmostEqual(
                r["se"] - b["source_se"], r["se_vs_ham_pp"], places=5
            )
            if r["condition"] == "full":
                self.assertAlmostEqual(r["se"], b["local_se"], places=5)


if __name__ == "__main__":
    unittest.main()
