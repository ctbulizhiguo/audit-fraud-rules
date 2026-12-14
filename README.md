# Replication package — From alerts to audits

Code, trained rule base, and result files for the manuscript
**“From alerts to audits: sparse fuzzy-rule explanations for
review-fraud detection.”**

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

## License

Code is released under MIT; results/rule base under CC BY 4.0.

See `LICENSE` and `LICENSE-CC-BY-4.0` for the full license texts. These
licenses apply only to the authors' original materials in `code/`, `results/`,
and `rules/`. The original benchmark datasets and processed model inputs are
not redistributed and remain under their respective terms; third-party
dependencies also retain their own licenses.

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
python code/ablation.py mechanism   # six-relation descriptive diagnostic
```

The ablations cover graph aggregates, rule capacity, product versus
geometric-mean activation, and removal of the multivariate logistic head.
The relation diagnostic uses training nodes and training labels only. It
excludes self-loops and computes the weighted fraction of edges joining
nodes with the same proxy label. Its null is the exact expected agreement
under random label permutations on the fixed graph with class counts held
fixed. Each per-graph ablation removes that graph's degree and four
neighbor-mean candidates, then reselects k16 using training data only.

`results/relation_mechanism.json` reports excess training-label homophily,
per-graph AUC losses, and their Spearman correlation across six graph
types. These graphs are nested within two datasets, so the correlation is
exploratory and descriptive rather than six independent confirmatory
samples. It does not identify causal coordination or test equilibrium
regimes. RTR and UPU contribute no columns to the full k16 in any seed;
their zero rounded losses therefore do not establish that those graphs
lack information outside the selected representation.

## Sparse heads and accuracy--audit-burden trade-off

```bash
python code/ablation.py sparse 42          # YelpChi; repeat for all five seeds
python code/ablation.py sparse_merge
python code/ablation_amazon.py sparse 42   # FraudAmazon; repeat for all five seeds
python code/ablation_amazon.py sparse_merge
```

The frozen candidate objective is balanced log-loss plus
`(1/C) sum_r rho_r |w_r|`, where low-coverage rules receive larger penalties
for positive `gamma`. The grid is `C={0.003,0.01,0.03,0.1,0.3,1.0}` and
`gamma={0,0.5,1}`; `gamma=0` is the uniform-L1 control. Candidates must stay
within 0.005 validation AUC and 0.02 validation G-mean of the dense head.
Selection then minimizes per-alert material rules and global effective rules,
with validation performance as tie-breakers. A fixed performance-first
fallback applies when no candidate is feasible. Test data are not used for
selection.

YelpChi selects uniform L1 in all five seeds. FraudAmazon selects uniform L1
in four seeds and `gamma=0.5` in one; one Amazon seed uses the fallback.
The aggregate files are `results/audit_sparse_yelp.json` and
`results/audit_sparse_amazon.json`. They include performance, per-alert
material rules, global effective rules, Top-8 contribution mass, displayed-
rule residuals, and exact full-antecedent signature overlap. The measured
full-signature cross-seed Jaccard is zero for both dense and sparse heads;
this is distinct from the released top-20 atypical-term semantic overlap.

For YelpChi only, `gamma=1,C=1` was excluded before complete test evaluation
because liblinear exceeded 300 seconds on seed 42 and an objective-matched
SAGA probe did not converge within 3000 total epochs. Nonconverged weights
are never used. The probe and its checkpoint are retained for transparency;
the 17 remaining candidates use liblinear. Per-candidate caches are stored
in `results/audit_sparse_candidates/` so interrupted runs can resume.

### Audit cases and threshold sensitivity

```bash
python code/audit_sensitivity.py
python code/plot_case_study.py
python code/make_asoc_figures.py
```

The sensitivity protocol is frozen in `code/audit_sensitivity.py`. For each
released selected head, materiality varies over
`tau={0.001,0.005,0.01,0.02,0.05}` and display size over `k={4,8,16}`.
The aggregate endpoints are means over the five per-seed alert medians.
For YelpChi, material counts fall from 10.6 to 6.4 over this tau range and
Top-4/Top-8/Top-16 mass is 0.722/0.924/0.999. For FraudAmazon, the counts
fall from 6.4 to 3.6 and the corresponding mass is 0.964/0.999/1.000.

A separate validation-only analysis repeats selection over nine pairs of AUC
tolerance `{0,0.005,0.01}` and G-mean tolerance `{0.01,0.02,0.05}`. It uses
no test metric. The baseline configuration is recovered in 41/45 YelpChi and
29/45 FraudAmazon seed-tolerance combinations; fallbacks occur in 3 and 12
combinations. Thus low material-count burden persists across audit thresholds,
but exact configuration selection is not uniformly stable, especially on
FraudAmazon seed 555.

`results/audit_cases.json` contains paired dense/sparse decompositions on the
same test rows. Typical and borderline cases use the deterministic selection
rules stored in the artifact; all four cases are proxy-label negative. The
YelpChi borderline case remains a counterexample to uniformly easy auditing,
with 41 material sparse rules and absolute residual 1.384. Full per-seed
outputs are `results/audit_sensitivity_<dataset>_seed<seed>.json`, and the
aggregate is `results/audit_sensitivity.json`. Release-comparison deltas are
retained for every reconstruction. YelpChi sparse heads use the released
candidate caches; Amazon sparse heads are deterministically refit. Dense
LBFGS refits are used only for illustrative paired cases, not to replace any
released aggregate result.

### Cross-representation audit cost

```bash
python code/audit_cost.py
```

`results/audit_cost.json` directly reconstructs display load on each model's
own test alerts (probability > 0.5). It sums non-training-modal antecedents
of all material FIS rules within each alert, counts material standardized
L1-LR feature terms, and counts actual DT root-to-leaf splits. Reported
entries are means and population standard deviations over five per-seed
medians; terms per alert are never obtained by multiplying marginal count
and length summaries. Sparse FIS heads use the released candidate caches.
Dense heads, the selected L1-LR head, and the selected-depth DT are
deterministically refit only to reconstruct their frozen-model displays;
test data are used solely for evaluation, and release checks are recorded.
Feature terms, fuzzy antecedents, and tree splits are descriptive display
items, not interchangeable effort units or measured auditor time. The main
experiment is not rerun. The table is discussed in Section 5.10.

### FURIA-inspired fuzzy rule baseline

```bash
python code/fuzzy_baseline.py 42          # YelpChi; repeat for 7,123,2024,555
python code/fuzzy_baseline.py merge
python code/fuzzy_baseline_amazon.py 42   # FraudAmazon
python code/fuzzy_baseline_amazon.py merge
```

`results/fuzzy_baseline.json` and `results/fuzzy_amazon.json` report the
five-seed FURIA-inspired baseline: five fuzzy sets per feature, at most five
antecedents per rule, at most 50 rules per class, and a decision threshold
selected on validation to maximize G-mean. The script reproduces the
manuscript's 40/20/40 splits and k16 selection exactly; it asserts the test
labels and the selected features against `results/scores_5seed/*.npz` and
`results/amazon_seed*.json` before training. This compact reimplementation
omits the original FURIA's IMSCI antecedent refinement and is not the
original FURIA implementation, as disclosed in the manuscript.

### Audit reconstruction and display budget

```bash
python code/audit_reconstruction.py
```

`results/audit_reconstruction.json` reports how many top signed rule
contributions are needed to recover the score-margin direction for the
FURIA-inspired learner (k=4/8/16) over every test case, not only thresholded
alerts, together with the released FIS display budget (Top-k mass and
residual). The aggregate FIS artifacts do not include the per-alert
contribution matrix; the released reconstruction scripts regenerate it by
refitting the membership functions and released model configurations.

### Same-input L1-LR control and paired intervals

```bash
python code/audit_controls.py yelp 42     # repeat for 7, 123, 2024, 555
python code/audit_controls.py amazon 42   # repeat for 7, 123, 2024, 555
python code/audit_controls.py merge
```

The control reconstructs the same train-only k16 columns, standardizes them
with training statistics, and applies the same C grid, class weights,
validation constraints, and ordered selection rule. L1-LR selects `C=0.01`
on every YelpChi seed and `C=0.1` once plus `C=0.03` four times on Amazon;
no seed uses the fallback. Its sparse test AUC is `0.839374` on YelpChi and
`0.968587` on FraudAmazon. Feature terms and fuzzy-rule terms are different
explanation units, so their burden counts are not treated as interchangeable.

`results/audit_controls.json` also reports 95% paired t intervals over the
five seed-level sparse-minus-dense differences. For FIS material-rule
medians, the mean changes are `-28.8` on YelpChi and `-36.8` on Amazon;
the corresponding AUC changes are `+0.001368` and `-0.003918`. These
intervals describe split variability, not independent cross-domain
confirmation. Per-seed control outputs are saved as
`results/audit_l1lr_<dataset>_seed<seed>.json`.

## Ensemble envelope and selective prediction

```bash
python code/it2_formal.py           # YelpChi; aggregate released five-seed scores
python code/it2_amazon.py 42        # FraudAmazon; repeat for the other seeds
python code/it2_amazon.py merge
```

`it2_formal.py` reads the same `results/scores_5seed/fis_seed*.npz` files
used for the manuscript tables. It does not retrain a second envelope.
Retained sets contain exact sample counts after stable sorting by envelope
width, so tied uncertainty values cannot change the requested coverage.
In `it2_formal.json`, `spearman_U_err` is the mean and population standard
deviation across seeds, whereas `spearman_U_err_pooled` pools all five test
sets and corresponds to the pooled value reported in the manuscript.

`it2_amazon.py` reads the validation-selected `(C,R_cap)` for each seed
from `results/amazon_seed<seed>.json`; it does not use a separate fixed
configuration. It uses the same exact-count retained-set convention. The
`risk_coverage_margin` block is an equal-coverage control that stably sorts
`-abs(centroid-0.5)` and therefore retains the largest-margin cases. The
script also saves `results/scores_5seed/amazon_fis_seed<seed>.npz` with
`yte`, `cent`, and `U` for independent verification. At 50% coverage,
mean retained AUC is 0.9878 for the envelope and 0.9840 for the margin.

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

`results/interpretability.json` also contains `rule_audit_baselines` with
unrounded coverage, full-base atypical-term counts, Top-100 antecedent
overlap, and a fixed-seed random-pair reference. `alert_audit` includes
the expected mass from drawing eight material rules uniformly without
replacement. These distributional audits describe seed 42; the separate
`stability` command provides the cross-seed checks.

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
results, and checks the stability and capacity artifacts. It also verifies
all FIS and L1-LR sparse selections, headline audit metrics, paired
intervals, and the disclosed YelpChi runtime exclusion. It also independently
reconstructs every Amazon envelope and margin retained set from the released
per-seed scores.

## Notes

- Do not recompute `top8/top4` on the full sample; feature selection is
  train-only.
- KMeans may emit `ConvergenceWarning` for zero-inflated features with
  fewer than three distinct values. This is expected and is handled by the
  spread floor.
- Recent SciPy versions may emit a sparse-matrix deprecation warning while
  loading the MAT files; it does not affect the saved numerical results.

## Revision branch (ASOC-D-26-19881, revision-p0)

The revision experiments live under `code/revision/` and write to
`results/revision/`. They use effective Gaussian width
`sigma_eff = sqrt(F)*sigma` (F=16), a reachable typical-profile (median)
audit reference, support-based rule quality, a user-disjoint YelpChi split,
and AUC/AP as primary metrics. The source code also reports zero-activation
and mean-activation sensitivities. See `code/revision/README.md` and
`results/revision/manifest.json` for the protocol, environment and commands.

Revision outputs include the main dense/sparse results, L1 controls,
operating-point/total-display metrics, rule audits, per-graph ablations,
selection and threshold sensitivity, user-disjoint analyses, strict-product
sensitivity, and corrected rule-identity stability.
