# ASOC-D-26-19881 revision pipeline (branch revision-p0)

This directory contains the revised experiments for the first revision round.
It uses the public data in `replication/data/` and writes to
`replication/results/revision/`.

## Protocol (frozen)

- Numeric threads are pinned to 1 (`OMP/MKL/OPENBLAS/NUMEXPR`), with
  `OMP_DYNAMIC=FALSE`, before NumPy/SciPy/scikit-learn import. This is required:
  scikit-learn 1.6.1 KMeans can return different membership centres for the
  same random_state under the default thread count. The pinned rerun is the
  source of all numbers in the current revision.

- Effective membership width: `sigma_eff = sqrt(F) * sigma` (F=16), product t-norm.
- Primary audit reference: coordinate-wise median of the training input
  (typical profile). Raw zero-activation and mean training activation are also
  reported as sensitivities.
- Rule quality: raw support, support-based coverage, Beta-shrunk
  consequent/confidence (alpha=1 primary; alpha=5 sensitivity).
- Dense head: validation-selected over C in {0.1,0.3,1.0}, R in {1000,2000}.
- Sparse head: same C/gamma grid, selection order by typical-profile material
  rules, effective base, validation AUC/G-mean, gamma, C. All 18 candidates
  (including gamma=1,C=1) are attempted.
- Main comparison use AUC and AP; F1/G-mean are threshold-dependent and are
  reported separately with the per-model policy.
- YelpChi user-disjoint split: whole R-U-R connected components assigned by
  StratifiedGroupKFold (folds 0,1 test; fold 2 validation; folds 3,4 train).

## Commands (from replication root)

```bash
# FIS per seed (repeat every seed/split; Yelp has random and user_disjoint)
python code/revision/run_fis.py yelp 42 random
python code/revision/run_fis.py yelp 42 user_disjoint
python code/revision/run_fis.py amazon 42 random

# L1 control
python code/revision/run_l1.py yelp 42 random

# Aggregation and audit analyses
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
```

`core.py` implements the shared data/split/model/audit code. The user-disjoint
precheck from the first assessment is kept separately under
`submission_asoc_v2/review_checks/`. The results
directory contains per-seed JSON/NPZ outputs and aggregate summaries. The
environment used for the revision results is recorded in
`results/revision/manifest.json` (Python 3.13.3, numpy 2.2.4, scipy 1.15.2,
scikit-learn 1.6.1). The manifest also records the pinned thread settings. Baseline AUC rows that were not rerun in this revision
remain submitted-run context values and are documented as such.

The first-round memo is in
`submission_asoc_v2/修订第一轮结果与决策.docx`; the revised manuscript and
response letter are under `submission_asoc_v2/`.
