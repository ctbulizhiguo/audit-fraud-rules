# Replication package — From alerts to audits

Code, rule base, and result files for the manuscript
**"From alerts to audits: rule-level interpretability and selective
prediction for review-fraud detection."**

## Contents

```
code/       experiment and figure scripts
rules/      learned rule base (fis_rules.csv)
results/    aggregate result files reported in the paper
            (including scores_5seed/ and risk_coverage_5seed.json)
```

## Environment

Tested with Python 3.11 and

```
numpy>=1.24
scipy>=1.10
scikit-learn>=1.2
matplotlib>=3.6
```

Install with `pip install -r requirements.txt`.

## Data

The raw benchmarks are not redistributed here; download them from their
original distributors and place them under `data/`:

- **YelpChi**: `YelpChi.mat` from the ODDS repository (Stony Brook
  University), containing `features`, `label`, `net_rur`, `net_rtr`,
  `net_rsr`, `homo`.
- **FraudAmazon**: `Amazon.mat` from the UCSD Amazon review data
  collection (Musical Instruments), same fields with 25 features.

Expected layout:

```
data/YelpChi.mat
data/Amazon.mat
```

## Reproducing the results

All commands are run from the project root (the folder that contains
`data/` and `results/`); the scripts write to `results/`.

### Main comparison, ablation, FIS

```bash
python code/experiment_formal2.py 42      # one seed
python code/experiment_formal2.py 7
python code/experiment_formal2.py 123
python code/experiment_formal2.py 2024
python code/experiment_formal2.py 555
python code/experiment_formal2.py merge   # -> results/formal_main_table.json
```

Seeds are `42, 7, 123, 2024, 555`; splits are stratified 40/20/40.

### Interpretable baselines (DT, GAM, EBM0, EBM)

```bash
python code/interp_baselines.py           # YelpChi
python code/interp_baselines_amazon.py    # FraudAmazon
```

### Ensemble envelope and selective prediction

```bash
python code/it2_formal.py 42
python code/it2_formal.py merge
```

### Five-seed per-sample scores and equal-coverage comparison

```bash
python code/run_5seed_scores.py           # writes results/scores_5seed/
python code/aggregate_5seed.py            # -> results/scores_5seed/risk_coverage_5seed.json
```

### Interpretable baselines: per-sample scores

```bash
python code/run_interp_scores.py          # DT, GAM (and EBM if interpret is installed)
python code/aggregate_all.py              # equal-coverage table incl. DT/GAM
```

### Rule-base case study and figures

```bash
python code/plot_case_study.py            # Figure 3 (decomposition; original version)
python code/make_asoc_figures.py          # regime / risk-coverage / residual figures
```

### Pilot: envelope vs margin on the saved arrays

```bash
python code/risk_coverage_pilot.py        # uses results/it2_plot_arrays.npz
```

### Paired tests

```bash
python code/paired_auc_delong.py --npz results/scores_5seed/fis_seed42.npz --a cent --b p_lr
```

## Rule base

`rules/fis_rules.csv` is the YelpChi rule base for the configuration
reported in the paper (`C=1.0`, `R=2000`, seed 42). Columns: rule index,
antecedent terms, consequent, confidence, mean firing, coverage, head
weight. The full antecedent is a 16-term conjunction; the CSV stores the
terms that deviate from each feature's modal level.

## Notes

- `experiment_formal2.py` uses train-only feature selection; do not
  recompute `top8/top4` on the full sample.
- KMeans may emit `ConvergenceWarning` for zero-inflated features with
  fewer than three distinct values; this is expected and is handled by
  the spread floor.
- The GNN rows in the paper are standard GCN/GraphSAGE/R-GCN under the
  paper's protocol and are not tuned for class imbalance; the specialized
  fraud GNNs (CARE-GNN, PC-GNN, BWGNN) are cited but not re-run.
