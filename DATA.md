# Data sources and checksums

The experiments use two public multi-relation fraud benchmarks originally
introduced by Dou et al. (CARE-GNN, CIKM 2020). Raw data are **not**
redistributed in this git repository (`data/` is git-ignored). Download the
exact `.mat` files from the original authors' repository below and place them
directly under `data/` in this repository root.

## Exact download URLs and verification

These are the original-author distribution files (identical byte-for-byte to
the files used in all runs in this repository):

- **YelpChi** (`YelpChi.mat`, containing `net_rur`, `net_rtr`, `net_rsr`, `homo`):
  - Archive: `YelpChi.zip` from `YingtongDou/CARE-GNN` (`data/YelpChi.zip`)
  - Direct URL: `https://raw.githubusercontent.com/YingtongDou/CARE-GNN/master/data/YelpChi.zip`
  - Archive size: 17,980,652 bytes; archive SHA-256:
    `3a31296b951e6c8158dddb783ff2c62709fa987d106bbe21e59f8e119053cec3`
  - Extracted file `YelpChi.mat` size: 207,676,376 bytes; SHA-256:
    `fedb35a8fa539b27866244d3515a47a76b20080cdacb33112da3458fd2487b42`

- **FraudAmazon** (`Amazon.mat`, containing `net_upu`, `net_usu`, `net_uvu`, `homo`):
  - Archive: `Amazon.zip` from `YingtongDou/CARE-GNN` (`data/Amazon.zip`)
  - Direct URL: `https://raw.githubusercontent.com/YingtongDou/CARE-GNN/master/data/Amazon.zip`
  - Archive size: 26,122,297 bytes; archive SHA-256:
    `c1b7a1f8cd8621467d5121b690fef61a7d398e4f582232bb3e8a154424f7a5b9`
  - Extracted file `Amazon.mat` size: 222,634,416 bytes; SHA-256:
    `4b7e3f9cccc62b736792707393ccd74332a1a0592dba128ac6b2989bf1ee9d63`

Download and place from this repository root:

```bash
mkdir -p data
curl -L https://raw.githubusercontent.com/YingtongDou/CARE-GNN/master/data/YelpChi.zip -o /tmp/YelpChi.zip
curl -L https://raw.githubusercontent.com/YingtongDou/CARE-GNN/master/data/Amazon.zip -o /tmp/Amazon.zip
unzip -j /tmp/YelpChi.zip YelpChi.mat -d data/
unzip -j /tmp/Amazon.zip Amazon.mat -d data/
shasum -a 256 data/YelpChi.mat data/Amazon.mat
# Expected SHA-256 (first 16 hex chars shown here; compare full strings above):
# YelpChi.mat: fedb35a8fa539b27...   Amazon.mat: 4b7e3f9cccc62b73...
```

(The legacy DGL URL host `data.dgl.ai` currently does not resolve; the original
CARE-GNN GitHub repository above hosts the identical zip archives, verified by
Git blob SHA-1 `cefd1e52...` and `9f5cbfdec...`.)

## Dataset properties and label files

### YelpChi

- 45,954 review nodes, 32 behavioral features; three relation graphs
  (`net_rur`, `net_rtr`, `net_rsr`) plus `homo`.
- `label` values in the MAT file: 0 (39,277 nodes) and 1 (6,677 nodes,
  14.53%); labels are Yelp production-filter decisions (proxy ground truth).
- Reference: Rayana and Akoglu, KDD 2015; Dou et al., CIKM 2020.

### FraudAmazon

- 11,944 user nodes, 25 behavioral features; three relation graphs
  (`net_upu`, `net_usu`, `net_uvu`) plus `homo`.
- `label` values stored in the MAT file: 0 (11,123 entries) and 1 (821 entries).
- Important provenance fact for label interpretation: in DGL's official
  `FraudDataset` loader (`dgl/data/fraud.py`) and the GADBench convention, nodes
  with indices 0--3304 (3,305 nodes, all stored with `label = 0`) are treated as
  unlabeled and excluded from `_random_split` (`np.arange(3305, N)`), leaving
  8,639 labeled nodes (7,818 negative, 821 positive; positive rate 9.50% among
  labeled nodes). Labels derive from helpfulness-vote thresholds (users with
  >80% helpful votes benign, <20% fraudulent), not platform adjudication.
  All revised FraudAmazon experiments in this package (FIS, L1, ablations
  and all baselines) exclude indices 0--3304 and use only the 8,639
  labeled nodes for splits and evaluation.
- Official source-code evidence (DGL repository,
  `https://github.com/dmlc/dgl/blob/master/python/dgl/data/fraud.py`):
  - In `FraudDataset._random_split`:
    `if self.name == "amazon": # 0-3304 are unlabeled nodes` followed by
    `index = np.arange(3305, N)` (the pool used to draw train/val/test masks).
  - In `FraudAmazonDataset` docstring ("Statistics"): `Positive (fraudulent): 821`,
    `Negative (benign): 7,818`, `Unlabeled: 3,305`. Label construction stated in
    the same docstring: users with more than 80% helpful votes are benign and users
    with less than 20% helpful votes are fraudulent. Because unlabeled rows are
    encoded as `label = 0` in `Amazon.mat`, `unique(label) = {0, 1}` alone cannot
    distinguish proxy negatives from unlabeled placeholders; the official index
    convention above is what excludes them.
- Reference: Dou et al., CIKM 2020; Liu et al., WWW 2021.

## Offline validation without downloading data

`python code/revision/validate_revision.py` (offline default) checks all frozen
JSON/NPZ consistency without reading any `.mat` files, so it runs immediately
after `git clone` with no dataset download. Dataset files are needed only for
`--refit` and full training/refitting scripts.

## License

The datasets remain under the terms of their original distributors. Check the
original authors' repository and dataset pages before redistributing copies.
