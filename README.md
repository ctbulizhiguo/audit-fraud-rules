# Replication package — From alerts to audits

Code, trained rule base, and result files for the manuscript
**“From alerts to audits: rule-level interpretability and selective
prediction for review-fraud detection.”**

## What is included

```
code/       experiment, audit, baseline, and figure scripts
rules/      complete YelpChi rule base for the reported seed-42 model
results/    aggregate and per-seed results, including five-seed scores
```

The raw benchmarks and processed model inputs are **not redistributed**.
Download the original MAT files as described in `DATA.md`; the scripts
construct the processed inputs from them. Saved result files are included
so that the released tables and rule base can be audited without rerunning
the full experiments.

## Environment

The core numerical results were regenerated with Python 3.12 and the
versions pinned in `requirements.txt`. Install with:

```bash
pip install -r requirements.txt
```

PyTorch is required only by the GNN scripts. The `interpret` package is
required only by the EBM baselines; the remaining scripts do not import it.

## Data

Place the files below under `data/` in the project root:

```
data/YelpChi.mat
data/Amazon.mat
```

YelpChi contains 32 behavioral features and the relations
`net_rur`, `net_rtr`, `net_rsr`, and `homo`. FraudAmazon contains 25
behavioral features and `net_upu`, `net_usu`, `net_uvu`, and `homo`.
Both benchmarks provide proxy labels rather than adjudicated fraud.

All commands below are run from the project root. The scripts read `data/`
and write `results/`; the rule-audit command also writes `rules/`.

## Experimental protocol

- Seeds: `42, 7, 123, 2024, 555`.
- Stratified train/validation/test splits: `40/20/40`.
- Feature selection, membership fitting, rule learning, and logistic-head
  fitting use the training split only. Hyperparameters use validation AUC.
- Amazon features are standardized using training-split statistics.
- The FIS head is a class-weighted multivariate logistic regression over
  rule activations, not Platt scaling on a separate calibration set.
- The standard GCN/GraphSAGE/R-GCN baselines use class-weighted
  cross-entropy. Specialized imbalance-aware fraud GNNs are cited but not
  rerun.

## Main comparisons

### YelpChi

```bash
python code/experiment_formal2.py 42
python code/experiment_formal2.py 7
python code/experiment_formal2.py 123
python code/experiment_formal2.py 2024
python code/experiment_formal2.py 555
python code/experiment_formal2.py merge
```

### FraudAmazon

```bash
python code/experiment_amazon.py 42
python code/experiment_amazon.py 7
python code/experiment_amazon.py 123
python code/experiment_amazon.py 2024
python code/experiment_amazon.py 555
python code/experiment_amazon.py merge
```

For each Amazon seed, `(C,R_cap)` is selected on validation data from
`C={0.1,0.3,1.0}` and `R_cap={1000,2000}`. The selected configurations
are saved in `results/amazon_seed<seed>.json` and
`results/amazon_main_table.json`.

## Ablations

```bash
python code/ablation.py 42          # YelpChi; repeat for the other seeds
python code/ablation.py merge
python code/ablation_amazon.py 42   # FraudAmazon; repeat for the other seeds
python code/ablation_amazon.py merge
```

The ablations cover graph aggregates, rule capacity, product versus
geometric-mean activation, and removal of the multivariate logistic head.

## Ensemble envelope and selective prediction

```bash
python code/it2_formal.py 42        # YelpChi; repeat for the other seeds
python code/it2_formal.py merge
python code/it2_amazon.py 42        # FraudAmazon; repeat for the other seeds
python code/it2_amazon.py merge
```

`it2_amazon.py` reads the validation-selected `(C,R_cap)` for each seed
from `results/amazon_seed<seed>.json`; it does not use a separate fixed
configuration. Retained sets contain exact sample counts after sorting by
the envelope width, so tied uncertainty values cannot change the requested
coverage.

## Interpretable and GNN baselines

```bash
python code/interp_baselines.py
python code/interp_baselines_amazon.py
python code/gnn_baselines.py 42        # repeat for 7, 123, 2024, 555
python code/gnn_baselines.py merge
python code/gnn_amazon.py 42           # repeat for 7, 123, 2024, 555
python code/gnn_amazon.py merge
```

The GNN scripts use 120 maximum epochs, learning rate `0.01`, weight decay
`5e-4`, and class-weighted cross-entropy. Validation AUC is checked every
20 epochs, with early stopping after three checks without improvement.

## Five-seed scores and equal-coverage comparison

```bash
python code/run_5seed_scores.py
python code/aggregate_5seed.py
python code/run_interp_scores.py
python code/aggregate_all.py
```

The saved scores are under `results/scores_5seed/`. Paired DeLong tests can
be rerun, for example, with:

```bash
python code/paired_auc_delong.py \
  --npz results/scores_5seed/fis_seed42.npz --a cent --b p_lr
```

## Rule-base audit, stability, and capacity curve

```bash
python code/interpretability.py full 42
python code/interpretability.py stability
python code/interpretability.py sweep 50
python code/interpretability.py sweep 100
python code/interpretability.py sweep 200
python code/interpretability.py sweep 500
python code/interpretability.py sweep 1000
python code/interpretability.py sweep 2000
python code/interpretability.py sweep 4000
```

`full 42` exports `rules/fis_rules.csv` and
`results/interpretability.json`. The released rule base corresponds to
YelpChi, seed 42, `C=1.0`, `R_cap=2000`, and contains 2,000 data rows with
these fields:

- `rule_index`
- `rule_full`: all 16 antecedent terms and the consequent
- `rule_atypical`: only terms deviating from each feature's modal level
- `consequent`, `confidence`, `strength`, `coverage`
- `mean_firing`, `head_weight`, `effective_importance`

The rule consequent is a class-1 propensity estimated from training rule
activations. Its sign need not determine the final contribution of the
multivariate logistic head; final alert contributions are
`head_weight × activation`.

The capacity values `R=1000,2000` belong to the prespecified validation
grid. `R=4000` is a post-hoc capacity exploration and is not the selected
deployed configuration.

## Figures

```bash
python code/plot_case_study.py
python code/make_asoc_figures.py
python code/risk_coverage_pilot.py
```

## Validate the released assets

This check needs no raw data and no optional dependencies:

```bash
python code/validate_package.py
```

It verifies the rule schema and row count, reconstructs the Top-10 rule
ranking, checks Amazon configuration consistency across main and envelope
results, and checks the stability and capacity artifacts.

## Notes

- Do not recompute `top8/top4` on the full sample; feature selection is
  train-only.
- KMeans may emit `ConvergenceWarning` for zero-inflated features with
  fewer than three distinct values. This is expected and is handled by the
  spread floor.
- Recent SciPy versions may emit a sparse-matrix deprecation warning while
  loading the MAT files; it does not affect the saved numerical results.
