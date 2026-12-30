import tempfile
import unittest
from dataclasses import replace
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

from transfer_audit import (
    Cohort,
    calibration_pool,
    compare,
    cutoff,
    fixed_list,
    heldout_patients,
)
from transfer_audit.__main__ import demo, load_npz
from transfer_audit.core import random_reference
from transfer_audit.patients import selected_patients, uniform_reference


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = demo()

    def test_empirical_boundary(self):
        a = np.array([[1, 1, 1, 0, 0], [1, 2, 3, 4, 5]])
        np.testing.assert_array_equal(cutoff(a, 20), [1, 4])
        self.assertEqual((a > cutoff(a, 20)[:, None]).sum(), 1)
        self.assertEqual(cutoff([1, 2, 3], 10), 3)
        for bad in (0, 100, 1.5):
            with self.assertRaises(ValueError):
                cutoff(a, bad)
        for x in ([], [1, np.nan]):
            with self.assertRaises(ValueError):
                cutoff(x)

    def test_budget_reference_by_enumeration(self):
        for previous in range(6):
            original = np.arange(5) < previous
            for requested in range(6):
                adding = requested > previous
                eligible = np.flatnonzero(~original if adding else original)
                selections = []
                for choice in combinations(eligible, abs(previous - requested)):
                    z = original.copy()
                    z[list(choice)] = adding
                    selections.append(z)
                result = random_reference(original[None, :], np.array([requested]))[0]
                np.testing.assert_allclose(result, np.mean(selections, axis=0))
                self.assertAlmostEqual(result.sum(), requested)

    def test_cluster_leakage_and_invalid_inputs(self):
        d = self.d
        f = d.folds.copy()
        i = np.flatnonzero(np.diff(d.patient) == 0)[0]
        f[0, i] = (f[0, i] + 1) % 5
        for bad in (
            dict(folds=f),
            dict(folds=d.folds[:, :-1]),
            dict(patient=np.zeros_like(d.patient)),
            dict(source=d.source[0]),
            dict(y=d.y.astype(int) + 1),
            dict(cluster=np.full(len(d.y), -1)),
            dict(y=np.zeros_like(d.y)),
            dict(scores=d.scores * np.nan),
        ):
            with self.assertRaises(ValueError):
                replace(d, **bad)

    def test_npz_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.npz"
            np.savez(path, **vars(self.d))
            self.assertEqual(
                compare(load_npz(path), draws=15), compare(self.d, draws=15)
            )
            np.savez(path, **vars(self.d), unexpected=np.array(1))
            with self.assertRaises(ValueError):
                load_npz(path)

    def test_no_labels_in_local_rule(self):
        a = compare(self.d, draws=30)
        b = compare(replace(self.d, y=~self.d.y), draws=30)
        for key in (
            "source_flags",
            "local_flags",
            "lower",
            "higher",
            "equal",
            "local_disagreement",
        ):
            self.assertEqual(a[key], b[key])
        self.assertAlmostEqual(a["local_se"], b["local_fpr"])
        self.assertEqual(a["lower"] + a["higher"] + a["equal"], 1500)
        self.assertAlmostEqual(a["local_se"] - a["random_se"], a["delta_random"])

    def test_shared_miss_is_not_an_ensemble_mean(self):
        # Five folds of ten: first seed flags each melanoma, second flags none.
        y = np.arange(50) % 10 == 0
        x = np.zeros((1, 2, 50))
        x[0, 0, y] = 1
        d = Cohort(x, np.zeros((1, 2)), y, np.arange(50), np.arange(50)[None, :] // 10)
        r = compare(d, draws=20)
        for p in ["source", "local"]:
            self.assertEqual(r[p + "_miss"], 0)
            self.assertEqual(r[p + "_se"], 50)
            self.assertEqual(r[p + "_disagreement"], 10)
        self.assertEqual(r["delta_random"], 0)

    def test_reviewed_benign_image_is_not_melanoma_detection(self):
        pid = np.repeat(np.arange(25), 2)
        y = (pid % 5 == 0) & (np.arange(50) % 2 == 0)
        x = np.tile(np.arange(50) % 10 == 1, (1, 2, 1)).astype(float)
        d = Cohort(x, np.zeros((1, 2)), y, pid, pid[None, :] // 5, patient=pid)
        fixed = fixed_list(d, draws=25)
        held = heldout_patients(d)
        self.assertEqual(fixed["hit_pct"], 0)
        self.assertEqual(fixed["any_pct"], 100)
        self.assertEqual(fixed["all_patients_pct"], 20)
        self.assertEqual(held["held_any"], 100)
        self.assertEqual(held["held_hit"], 0)
        self.assertEqual(held["held_gap"], 100)

    def test_patient_coverage_against_exact_combinatorics(self):
        sizes = np.array([1, 3, 5])
        weights = np.array([[1, 1, 1], [0, 2, 1], [2, 3, 0]])
        n = weights @ sizes
        k = np.array([2, 3, 1])
        observed = uniform_reference(weights, sizes, n, k)
        for row, (m, q, w) in enumerate(zip(n, k, weights)):
            exact = (
                sum(t * (1 - comb(m - v, q) / comb(m, q)) for v, t in zip(sizes, w))
                / w.sum()
            )
            self.assertAlmostEqual(observed[row], exact)
        rank = np.array([1, 2, 2, 1, 0, 1, 2, 2, 2])
        for q in range(8):
            result = selected_patients(weights, rank, np.repeat(q, 3))
            for w, value in zip(weights, result):
                copies = [(p, j) for p in rank for j in range(w[p])]
                self.assertEqual(value, len(set(copies[:q])))

    def test_calibration_controls(self):
        d = replace(self.d, biopsy=np.ones_like(self.d.y))
        rows = calibration_pool(d, repeats=2)
        for r in rows[1:]:
            self.assertAlmostEqual(r["se"], rows[1]["se"])
            self.assertAlmostEqual(r["biopsy_fpr"], rows[1]["biopsy_fpr"])
        with self.assertRaises(ValueError):
            calibration_pool(replace(d, biopsy=~d.y))


if __name__ == "__main__":
    unittest.main()
