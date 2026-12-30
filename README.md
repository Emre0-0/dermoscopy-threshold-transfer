# Dermoscopy threshold transfer

Does a local review target improve melanoma sensitivity beyond the effect of changing the number of images reviewed? This repository compares a transferred cutoff with a local cutoff and with an adjustment of the original flags to exactly the same review volume as the local rule.

The analysis starts from **stored scores**, not images. It includes Python code, a synthetic example, aggregate result tables and tests. It is not a training pipeline, a diagnostic model or a clinical recommendation. The study's individual scores, identifiers, images and model weights are not distributed. Running the example checks the method; it cannot recover study results from aggregate tables.

## Run offline

From the repository root, use Python 3.11 and NumPy 2.3.5. A fresh virtual environment is recommended. Only the dependency installation needs a package source.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m transfer_audit --demo --targets 5 10 20 --patients --pool --draws 500
```

The example creates synthetic arrays in memory and writes aggregate JSON to standard output. For the study procedures, use 5,000 draws (the default). With the pinned NumPy version the synthetic 10% run has 634 images, 9.82% source flags and 10.34% held-out local flags. These are not clinical results.

To check the published tables without installing NumPy:

```sh
python -m unittest discover -s tests -p test_results.py -v
```

## What the comparisons mean

* **Source:** for each network, set the cutoff on held-out benign source images. Use `cutoff(benign_scores, 10)` on the last axis. Freeze the result for all local targets.
* **Local:** set a cutoff on all calibration images without using diagnoses. Each of five folds calibrates the other four in turn. Across ten partitions, every image contributes 40 held-out decisions per network. With calibration size n and target q%, flag strictly above the (floor(n*q/100)+1)-th highest score. Ties may reduce the number flagged. The held-out workload is not fixed.
* **Matched volume:** for each network and held-out fold, adjust the original flags within each site. Keep all original flags and add uniformly from the remainder if the local rule flags more; otherwise retain a uniform subset. Use exact expected probabilities, not one random draw. This is an analytical comparator, not a clinical alternative.
* **Shared misses:** average the fraction of melanoma images missed by every seed within a split, not by a thresholded ensemble. Pairwise disagreement is over all images. Sensitivity and false-positive rates are averages of individual-network rates.
* **Patient lists:** rank all images per network and take the top floor(n/10), breaking ties by input order. A patient with a selected benign image may still have every melanoma missed. Uniform sampling here means sampling an entire list without replacement, not modifying the source flags. Held-out thresholding and exact-length lists are separate analyses.
* **Calibration pool:** on identical biopsy-confirmed holdouts, vary which images supply the local cutoff. Two artificial controls pool the same number of images per site as the biopsy sample, with or without retaining all calibration melanomas. These controls use labels to construct pools, not to choose the percentile. They are not prospective rules.

## Analyze a local score file

Provide one NumPy `.npz` per cohort and architecture, with arrays in the same image order throughout. Use local integer codes, not names or clinical identifiers. Keep files outside the checkout. Object arrays, missing keys and unknown fields are rejected.

| Key | Shape | Meaning |
| --- | --- | --- |
| `scores` | S x T x N | Finite scores; higher means more suspicious. T >= 2. |
| `source` | S x T | One frozen source cutoff per model. |
| `y` | N | 1 for melanoma, 0 for benign. Both required. |
| `cluster` | N | Nonnegative integer resampling group, e.g. patient or lesion group. |
| `folds` | R x N | Integer codes 0 to 4 in each partition. Keep each cluster together. |
| `site` | N | Optional nonnegative integer per image; one site per cluster. Omit for a single stratum. |
| `patient` | N | Required for `--patients`. A patient must belong to one cluster. |
| `biopsy` | N | Required for `--pool`. Binary, includes all positives and some negatives. Each calibration fold needs biopsies. |

```sh
python -m transfer_audit --input ../local/scores.npz --targets 5 10 20
python -m transfer_audit --input ../local/scores.npz --patients --seed 70120
python -m transfer_audit --input ../local/scores.npz --pool
```

The targets option changes only the local cutoff in the paired comparisons. The patient and calibration-pool procedures always use 10%. Source and target images must already be separated, scores aligned, and eligibility and group membership checked before use. The program cannot detect overlap between unprovided source images and the scored cohort.

## Study settings and interpretation

The original comparison uses 3 source splits, 10 seeds per split, and 10 repeated five-fold partitions for each architecture. CNX denotes ConvNeXt-Base and DINO denotes DINOv2 ViT-B/14. DERM12345, Athens, PROVe-AI and HIBA informed the hypotheses. ISIC 2020 and BCN20000 were evaluated in the first stage; MSK 2020 and MILK10k in the second. Only ISIC 2020 uses hospital strata here. These are not eight independent confirmatory tests.

The primary comparison requires positive lower 95% bounds for **both** sensitivity differences for ConvNeXt-Base in ISIC 2020. Other targets and the pool and coverage checks are descriptive. The repository covers these score-level analyses, not every secondary test or study figure.

The paired sensitivity intervals resample melanoma clusters, source splits and seeds (seed 12). Shared-miss intervals resample melanoma clusters with decisions fixed (seed 11). Both use batches of 500 draws. Patient coverage intervals resample groups within site, rebuild each list and keep networks fixed (batches of 100). Patient-list seeds are 70120 through 70124, respectively, for ISIC 2020, Athens, DERM12345, HIBA and PROVe-AI. The matched calibration pools use seed 84901 and 30 draws per fold. Exact replay of simulation intervals also requires the same group order, partitions and NumPy version.

## Aggregate tables

Each row summarizes a cohort and architecture or a calibration condition. Rates are percentages, differences are percentage points. Bounds marked `lo` and `hi` are percentile limits. Counts are unscaled.

| File | Contents |
| --- | --- |
| [comparisons](results/comparisons.csv) | 10% target. `delta_source` and `delta_random` subtract the indicated benchmark from local sensitivity. The corresponding bounds are `source_lo/hi` and `random_lo/hi`. Lower/higher/equal count cutoff comparisons, not independent observations. |
| [alternate targets](results/alternate_targets.csv) | Same definitions at 5% and 20%. |
| [shared misses](results/shared_misses.csv) | Shared misses, local minus source change and pairwise disagreement for ISIC 2020 and BCN20000. |
| [patient budget](results/patient_budget.csv) | Distinct patients on fixed lists, uniform reference, and the gap between any alert and a melanoma hit among patients with melanoma. |
| [held-out patients](results/heldout_patients.csv) | All-patient representation and any alert versus true melanoma hit under source and held-out local cutoffs. |
| [calibration pool](results/calibration_pool.csv) | ISIC 2020. HAM = source, full = full local pool, site_n = size matched by site, site_n_pos = also retain all calibration melanomas, biopsy = biopsies only. |

The table tests check arithmetic and consistency across endpoints. They do not substitute for access to the underlying data or an independent validation study.
