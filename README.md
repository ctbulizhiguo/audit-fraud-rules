# Replication package — From alerts to audits

Code, trained rule bases, and result files for the manuscript
**“From alerts to audits: sparse fuzzy-rule explanations for
review-fraud detection”** (Applied Soft Computing, ASOC-D-26-19881).

## Two versions in this repository

**The default `main` branch (and `revision-p0`) contains the revised package.**
This repository contains **both** the revised package (`code/revision/`,
`results/revision/`) and the initial-submission (v1) pipeline. They do **not** share the same fitted FIS
numbers or the same numerical environment:

- **Revised package (use this for the revised manuscript)**: scripts in
  `code/revision/`, frozen outputs in `results/revision/`, lock file
  `requirements.txt`, protocol manifest `results/revision/manifest.json`.
- **Initial submission v1 (context baselines only)**: scripts directly under
  `code/`, v1 outputs directly under `results/` (plus `rules/fis_rules.csv`),
  lock file `requirements-v1.txt`. Non-FIS baseline rows in
  Table 2 and Supplementary Table S2 (YelpChi only) are carried over from v1;
  they are not produced by `code/revision/` and not part of `requirements.txt`'s
  numerical target. All FraudAmazon baseline rows in Table 12 and Supplementary
  Table S3 were rerun on the official labeled-node split by
  `code/revision/run_amazon_baselines.py`.

```
code/revision/   revised FIS, L1 control, splits, audit, and ablation scripts
code/            initial-submission (v1) scripts (kept for baseline provenance)
results/revision/ frozen five-seed revised JSON/NPZ results and manifest
results/         initial-submission (v1) result files
rules/           initial-submission (v1) seed-42 rule table (strength-based)
```

The raw MAT benchmarks are **not** redistributed in git (see `DATA.md`).

## License

Code is released under MIT; results/rule base under CC BY 4.0. The original
benchmark datasets remain under their distributors' terms.

## Environments and thread pinning

**Revised package (`code/revision/`)**: the frozen revision results were produced
with **Python 3.13.3, NumPy 2.2.4, SciPy 1.15.2, scikit-learn 1.6.1**
(`joblib 1.5.3`, `threadpoolctl 3.6.0`); see `results/revision/manifest.json`.
Install from the replication root:

```bash
python3.13 -m venv .venv-revision   # or use an existing Python 3.13.3 environment
source .venv-revision/bin/activate
pip install -r requirements.txt
```

**Thread pinning is mandatory for bit-level KMeans reproducibility.** In
scikit-learn 1.6.1, KMeans membership fitting can return different centres for
the same `random_state` when numeric thread counts differ. Export these variables
in the shell **before** starting Python (entry scripts also set them at the top,
but shell-level export protects BLAS initialization as well):

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OMP_DYNAMIC=FALSE
```

`core.py` also enforces these variables before importing NumPy when it is the
first numerical module imported; if another library already imported NumPy in
the same interpreter, start a fresh process with the shell exports above.

**Legacy v1 baselines**: use Python 3.12 and `requirements-v1.txt`
(`numpy 2.4.4`, `scipy 1.18.1`, `scikit-learn 1.9.0`) only when intentionally
reproducing non-rerun v1 baseline context values. Do not mix that environment
with `results/revision/` FIS refits. PyTorch and `interpret` are only needed for
v1 GNN and EBM scripts.

### FraudAmazon official labeled-node split and matched baselines

`Amazon.mat` stores 0/1 labels for all 11,944 rows, but by the official DGL
`FraudDataset` convention (`dgl/data/fraud.py`, `_random_split` using
`np.arange(3305, N)`) and CARE-GNN/GADBench evaluation convention, indices
`0..3304` (3,305 nodes, stored label 0) are unlabeled placeholders and are
excluded from every train/validation/test split in the revision. All revised
FraudAmazon experiments (FIS, L1, ablations, and all 14 baselines) split only the
remaining **8,639 labeled nodes** (7,818 label-0, 821 label-1, 9.50% positive)
with stratified 40/20/40 (seed 42: 3,455 / 1,728 / 3,456). Graph neighbor-mean
features and GNN/LabelProp propagation still use full-graph adjacency and node
features without propagating test labels.

All 14 FraudAmazon baselines are rerun with the exact `core.prepare` indices and
k16 columns by `code/revision/run_amazon_baselines.py`. Only that script needs
extra packages (`torch`, `interpret-core`); to avoid the heavy dashboard/SHAP
extras of the `interpret` meta-package, install the lean add-on lock into a clean
Python 3.13.3 environment:

```bash
python3.13 -m venv .venv-amz-base
source .venv-amz-base/bin/activate
pip install -r requirements-amazon-baselines.txt
# then export the five thread variables above and run:
for s in 42 7 123 2024 555; do
  python code/revision/run_amazon_baselines.py $s
done
python code/revision/run_amazon_baselines.py merge
```

Outputs are `results/revision/amazon/random/baselines_labeled_seed*.{json,npz}`
and `baselines_labeled_summary.json`. When a zero-inflated feature has fewer than
three distinct values, KMeans membership initialization (`fit_mfs`) may print a
benign sklearn `ConvergenceWarning` about distinct clusters; this is unrelated to
the sparse-head `solver_fit` convergence flag, is handled by the spread floor in
`fit_mfs`, and is deterministic under the pinned environment.

## Data

`python code/revision/validate_revision.py` (offline default) needs **no data
download** and can be run immediately after `git clone`.

To refit models or recompute activations (`--refit` or training scripts), place
`data/YelpChi.mat` and `data/Amazon.mat` under `data/` in the repository root.
Exact permanent download URLs (from the original CARE-GNN repository, verified
identical byte-for-byte to our inputs) and SHA-256 checksums are in `DATA.md`:

```bash
mkdir -p data
curl -L https://raw.githubusercontent.com/YingtongDou/CARE-GNN/master/data/YelpChi.zip -o /tmp/YelpChi.zip
curl -L https://raw.githubusercontent.com/YingtongDou/CARE-GNN/master/data/Amazon.zip -o /tmp/Amazon.zip
unzip -j /tmp/YelpChi.zip YelpChi.mat -d data/
unzip -j /tmp/Amazon.zip Amazon.mat -d data/
```

All commands below run from the **repository root**. The revision scripts read
`data/` and write `results/revision/` (`make_case_figure.py` writes
`results/revision/fig_decomp_revision.pdf` by default).

## Revision-p0 quick start, validation, and convergence audit

### Offline and refit validation

Fast offline check (verifies file presence, manifest thread settings, lock-file
pins, all 18 candidates per seed, selected weights vs. candidate matrix, frozen
NPZ predictions against reported AUC/AP/alerts, L1 scores, cross-file
consistency across `summary.json`, `operating_point.json`,
`selection_ablation.json`, `margin_abstention.json`,
`selection_sensitivity.json`, `stability.json`, and convergence-flag fields,
plus the FraudAmazon 8,639-labeled-node split totals, the R=1000 vs. R=2000
validation-tie identities on Amazon, rule-audit alert masks, and Amazon baseline
NPZ score vs. JSON metric consistency):

```bash
python code/revision/validate_revision.py
```

Strict environment and membership-refit check (no files written; rebuilds
activations in memory and compares `typical_A` with frozen NPZ to `<1e-10`):

```bash
python code/revision/validate_revision.py --check-env --refit --refit-seeds 42
```

Legacy `code/validate_package.py` checks **only v1** assets; it is not a
validator of `results/revision/`.

### Selection and convergence conventions

- All 18 `(C, gamma)` candidates in `C={0.003,0.01,0.03,0.1,0.3,1.0}` and
  `gamma={0,0.5,1}` — including `gamma=1, C=1` — are attempted for each of the
  three settings and five seeds (270 sparse-head fits in total).
- `liblinear` non-convergence is signalled by `ConvergenceWarning`, not an
  exception. `core.fit_sparse_head` captures `ConvergenceWarning` per fit and
  records `n_iter`, `max_iter`, warning messages, and a `converged` flag
  (`n_iter < max_iter` and no `ConvergenceWarning`). `run_fis.py` stores
  `solver_fit` in every candidate record, writes `all_candidates_converged`,
  and excludes any non-converged candidate from the selection pool.
- `results/revision/convergence_audit.json` aggregates the native `solver_fit`
  records of all 270 sparse-head fits written during the frozen deterministic
  run in the pinned manifest environment (converged counts, observed `n_iter`
  range, and per-candidate records).
- `results/revision/reproducibility_verification.json` records an independent
  verification: a fresh clean-directory rerun of the released `run_fis.py` for
  all 15 setting-seed combinations in the pinned environment compared against
  the released frozen run. Selected `(C, gamma)` configurations, `typical_A`,
  all sparse weights, all 270 candidate weight matrices, and all test AUCs matched
  with max abs diff `0.0` (270/270 candidates converged in both runs); only the
  dense LBFGS weights showed floating-point last-bit differences up to `2.04e-12`
  (dense test probability diff `1.78e-12`, dense AUC diff `0.0`).
- The sparse-head feasibility G-mean is computed at **decision threshold 0.5**
  (`protocol.threshold_gmean = 0.5` in per-seed JSON and in `manifest.json`),
  with tolerances `0.005` AUC and `0.02` G-mean relative to the dense head.
- KMeans thread-sensitivity evidence: `code/revision/check_kmeans_thread_sensitivity.py`
  tests unpinned vs. thread-pinned KMeans fits (unpinned runs may coincide on a quiet
  machine or diverge under different scheduling). Two recorded runs on the reference
  machine are preserved as `results/revision/kmeans_thread_sensitivity_prior_run.json`
  (unpinned runs differed; pinned runs identical) and
  `results/revision/kmeans_thread_sensitivity_reference.json` (20 unpinned repeats
  coincided on that sample; pinned runs identical). We cite thread sensitivity as a
  demonstrated source consistent with the historical ~0.001 differences, not their
  sole proven cause.

### Regenerating revised per-seed results and analyses

Run with the pinned environment and the shell thread exports above (outputs go
to `results/revision/`; to avoid overwriting the released frozen files, run in a
separate checkout or back up `results/revision/` first):

```bash
for s in 42 7 123 2024 555; do
  python code/revision/run_fis.py yelp $s random
  python code/revision/run_fis.py yelp $s user_disjoint
  python code/revision/run_fis.py amazon $s random
  python code/revision/run_l1.py yelp $s random
  python code/revision/run_l1.py yelp $s user_disjoint
  python code/revision/run_l1.py amazon $s random
done

for ds in yelp amazon; do
  for sp in random user_disjoint; do
    [ "$ds" = "amazon" ] && [ "$sp" = "user_disjoint" ] && continue
    python code/revision/aggregate.py $ds $sp
    python code/revision/operating_point.py $ds $sp
    python code/revision/stability.py $ds $sp
    python code/revision/top20_stability.py $ds $sp
    python code/revision/selection_sensitivity.py $ds $sp
    python code/revision/threshold_sensitivity.py $ds $sp
    python code/revision/selection_ablation.py $ds $sp
    python code/revision/margin_abstention.py $ds $sp
  done
done

# Strict product (random split) must run BEFORE ablation_revision.py, which embeds its results
for s in 42 7 123 2024 555; do
  python code/revision/strict_product.py yelp $s random
  python code/revision/strict_product.py amazon $s random
done

# Ablations; per-graph ablations also run on user-disjoint
for s in 42 7 123 2024 555; do
  python code/revision/ablation_revision.py yelp $s random
  python code/revision/ablation_revision.py yelp $s user_disjoint
  python code/revision/ablation_revision.py amazon $s random
done

python code/revision/case_audit.py yelp 42
python code/revision/case_audit.py amazon 42
python code/revision/make_case_figure.py

# FraudAmazon matched baselines (use the add-on lock environment above):
for s in 42 7 123 2024 555; do
  python code/revision/run_amazon_baselines.py $s
done
python code/revision/run_amazon_baselines.py merge
```

Rule audits (`rule_audit.py`) matching the released file set:

```bash
for s in 42 7 123 2024 555; do
  python code/revision/rule_audit.py yelp random $s dense
  python code/revision/rule_audit.py yelp user_disjoint $s dense
done
python code/revision/rule_audit.py yelp random 42 sparse
```

(The seed-42 dense top-10 rule audit is
`results/revision/yelp/random/rule_audit_dense_seed42.json`; the other dense
seed files are used for the cross-seed top-10 support and RUR-share summaries.)

See `code/revision/README.md` and `results/revision/manifest.json` for details.

---

## Legacy initial-submission (v1) pipeline and results (context baselines only)

> **Read this before using the sections below.** Everything from here down to
> `## Notes` describes the **initial submission (v1)** and its original numbers
> and rules (for example, v1 uniform-L1 selection counts, v1 exclusion of
> `gamma=1,C=1`, v1 zero full-signature overlap, v1 material-count curves, and
> the removed ensemble envelope). Those v1 values are **not** the revised
> manuscript's numbers and are **not** reproduced by `requirements.txt` on this
> branch. Use the Revision-p0 sections above and `results/revision/` for the
> revised work. To rerun legacy v1 scripts, use `requirements-v1.txt`.

All v1 commands run from the project root and write to legacy `results/` paths
and `rules/`.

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
