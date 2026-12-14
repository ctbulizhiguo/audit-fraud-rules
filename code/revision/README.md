# ASOC-D-26-19881 revision pipeline (branch revision-p0)

This directory contains the revised experiments for the first revision round.
It uses the public data in `replication/data/` and writes to
`replication/results/revision/`.

## Protocol (frozen)

- Effective membership width: `sigma_eff = sqrt(F) * sigma` (F=16), product t-norm.
- Primary audit reference: coordinate-wise median of the training input
  (typical profile). Raw zero-activation and mean training activation are also
  reported as sensitivities.
- Dense head: validation-selected over C in {0.1,0.3,1.0}, R in {1000,2000}.
- Sparse head: same C/gamma grid, support-based coverage, selection order by
  typical-profile material rules, effective base, validation AUC/G-mean,
  gamma, C. All 18 candidates (including gamma=1,C=1) are attempted.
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

# Aggregate, operating point, rule audit, stability, strict product
python code/revision/aggregate.py yelp random
python code/revision/operating_point.py yelp random
python code/revision/rule_audit.py yelp random 42 dense
python code/revision/stability.py yelp random
python code/revision/strict_product.py yelp 42 random
```

`core.py` implements the shared data/split/model/audit code.
The first-round summary is in `submission_asoc_v2/修订第一轮结果与决策.docx`.
