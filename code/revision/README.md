# ASOC-D-26-19881 revision pipeline (branch revision-p0)

This directory contains the revised experiments for the first revision round.
Run scripts from the **replication root**; data are read from `data/` and frozen
outputs are written to `results/revision/`.

## Pinned environment (required for exact reproduction)

- Python **3.13.3**, NumPy **2.2.4**, SciPy **1.15.2**, scikit-learn **1.6.1**
  (`joblib==1.5.3`, `threadpoolctl==3.6.0`), locked in the replication root
  `requirements.txt` and recorded in `results/revision/manifest.json`.
- Legacy `requirements-v1.txt` (Python 3.12, scikit-learn 1.9.0) belongs **only**
  to non-rerun v1 baseline context rows; running this directory's FIS pipeline
  under 1.9.0 produces different KMeans membership centres and will not match
  frozen activations.
- Numeric threads **must** be pinned to 1 before NumPy/SciPy/scikit-learn load.
  The scripts and `core.py` set these at import time, and shell-level export is
  the recommended way to guarantee BLAS/OpenMP initialization sees them:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_DYNAMIC=FALSE
```

## Protocol (frozen)

- Effective membership width: `sigma_eff = sqrt(F)*sigma` (`F=16`), product
  t-norm used consistently for rule strength during learning and inference.
- Primary audit reference: coordinate-wise median of training inputs (typical
  profile); raw zero-activation and mean training activation sensitivities.
- Rule quality: raw support `n_r`, support-based coverage `nu_r = n_r/n_train`,
  Beta-shrunk consequent `c~` and implied confidence `|2*c~ - 1|` (`alpha=1`
  primary, `alpha=5` sensitivity).
- Dense head: validation-selected over `C in {0.1,0.3,1.0}`, `R in {1000,2000}`.
- Sparse head: 18 `(C,gamma)` candidates over `C in {0.003,...,1.0}`,
  `gamma in {0,0.5,1}`; all 18 (including `gamma=1,C=1`) attempted for all 15
  setting-seed combinations (270 fits). Feasibility: validation AUC drop
  `<=0.005` and G-mean (computed at **threshold 0.5**) drop `<=0.02`.
  Feasible candidates ordered by typical-profile median material rules among
  alerts, effective base `|w|>0.01`, validation AUC, validation G-mean, `gamma`,
  `C`; fallback orders lexicographically by validation AUC then G-mean.
- FraudAmazon split: official labeled subset only — indices `3305..11943` of
  `Amazon.mat` (8,639 labeled nodes; indices `0..3304` are unlabeled placeholders
  per DGL `FraudDataset._random_split` and GADBench convention). Stratified
  40/20/40 split on that pool; full graph adjacency is used for neighbor features.
- Convergence accounting: `core.fit_sparse_head` captures `ConvergenceWarning`
  per fit and records `n_iter`, `max_iter`, warnings, and `converged`. Only
  converged candidates are eligible for selection. `results/revision/convergence_audit.json`
  aggregates the native `solver_fit` records of all 270 fits in the frozen run.
  Independent clean-directory rerun agreement for all 15 setting-seed runs is
  recorded in `results/revision/reproducibility_verification.json`.
- Burden metrics `m`, Top-8 mass, and residual in Table 8 are computed on alerts
  (`p > 0.5`), whereas `dir@8` and `k_0.1` are computed on all test cases.
- Main accuracy metrics: AUC and AP. F1/G-mean are descriptive only (supplement).

## Validation

From the replication root:

```bash
python code/revision/validate_revision.py
# Strict environment + in-memory membership/typical_A refit check:
python code/revision/validate_revision.py --check-env --refit --refit-seeds 42
```

## Commands (from replication root)

See the full loop commands in the top-level `README.md` section
`Revision-p0 quick start, validation, and convergence audit`. Per-script usage:

```bash
python code/revision/run_fis.py yelp 42 random          # or user_disjoint
python code/revision/run_fis.py amazon 42 random
python code/revision/run_l1.py yelp 42 random
python code/revision/aggregate.py yelp random
python code/revision/operating_point.py yelp random
python code/revision/rule_audit.py yelp random 42 dense
python code/revision/stability.py yelp random
python code/revision/top20_stability.py yelp random
python code/revision/strict_product.py yelp 42 random
python code/revision/ablation_revision.py yelp 42 random
python code/revision/selection_sensitivity.py yelp random
python code/revision/threshold_sensitivity.py yelp random
python code/revision/selection_ablation.py yelp random
python code/revision/margin_abstention.py yelp random
python code/revision/case_audit.py yelp 42
python code/revision/make_case_figure.py

# FraudAmazon labeled-split baselines (requires requirements-amazon-baselines.txt):
python code/revision/run_amazon_baselines.py 42
python code/revision/run_amazon_baselines.py merge
```
