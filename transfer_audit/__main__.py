"""Offline command-line entry point. Only aggregate results go to stdout."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import Cohort, calibration_pool, compare, cutoff, fixed_list, heldout_patients


def demo():
    """Construct independent synthetic observations, not a subset of study records."""
    rng = np.random.default_rng(91)
    p = 200
    patient = np.repeat(np.arange(p), rng.integers(1, 6, p))
    site = patient % 3
    n = len(patient)
    y = rng.random(n) < 0.14
    biopsy = y | (rng.random(n) < 0.19)
    folds = np.array([rng.permutation(p)[patient] % 5 for _ in range(10)])
    latent = rng.normal(size=n) + 1.1 * y + 0.15 * site
    scores = latent + rng.normal(scale=0.38, size=(3, 10, n))
    # Separate benign calibration samples with a different score distribution.
    source = cutoff(rng.normal(loc=0.6, size=(3, 10, 300)))
    return Cohort(scores, source, y, patient, folds, site, patient, biopsy)


def load_npz(path):
    required = {"scores", "source", "y", "cluster", "folds"}
    allowed = required | {"site", "patient", "biopsy"}
    with np.load(path, allow_pickle=False) as arrays:
        if not required.issubset(arrays.files) or set(arrays.files) - allowed:
            raise ValueError("unexpected or missing input arrays; see README")
        return Cohort(**{name: arrays[name] for name in arrays.files})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    inputs = ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--demo", action="store_true", help="use synthetic data only")
    inputs.add_argument(
        "--input", type=Path, help="local NPZ for one cohort and architecture"
    )
    ap.add_argument(
        "--targets", type=int, nargs="+", default=[10], help="local targets in percent"
    )
    ap.add_argument(
        "--draws", type=int, default=5000, help="bootstrap draws (study: 5000)"
    )
    ap.add_argument(
        "--seed", type=int, default=70120, help="patient-list bootstrap seed"
    )
    ap.add_argument(
        "--patients", action="store_true", help="also audit the 10%% patient lists"
    )
    ap.add_argument(
        "--pool", action="store_true", help="also vary the 10%% calibration pool"
    )
    args = ap.parse_args()
    try:
        data = demo() if args.demo else load_npz(args.input)
        result = {
            "synthetic": args.demo,
            "draws": args.draws,
            "comparisons": [compare(data, p, args.draws) for p in args.targets],
        }
        if args.patients:
            result["fixed_list"] = fixed_list(data, args.draws, args.seed)
            result["heldout_patients"] = heldout_patients(data)
        if args.pool:
            result["calibration_pool"] = calibration_pool(data)
    except (ValueError, OSError) as error:
        ap.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False, default=lambda v: v.item()))


if __name__ == "__main__":
    main()
