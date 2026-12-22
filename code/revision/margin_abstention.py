# -*- coding: utf-8 -*-
"""Margin-based abstention for the dense/sparse FIS and L1 control."""
import argparse
import json
import os
import sys

# Pin numeric thread pools before NumPy/SciPy/scikit-learn import.  Without
# this, KMeans (scikit-learn 1.6.1) can return different centres for the same
# random_state under the default OpenMP thread count, which breaks
# reproducibility of the FIS results.
import os as _os
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    _os.environ[_var] = "1"
_os.environ["OMP_DYNAMIC"] = "FALSE"
del _os, _var

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from revision import core  # noqa: E402

COVERAGES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]


def retained_auc(y, p, coverage):
    n = len(y)
    k = int(round(coverage * n))
    margin = np.abs(p - 0.5)
    idx = np.argsort(-margin, kind="mergesort")[:k]
    return float(core.metrics_basic(y[idx], p[idx])["AUC"]), k


def main(dataset, split):
    base = os.path.join(core.ROOT, "results", "revision", dataset, split)
    out = {"dataset": dataset, "split": split, "coverages": COVERAGES,
           "models": {}}
    for model, fname, key in [
        ("FIS_sparse", "seed{s}.npz", "p_sparse_test"),
        ("FIS_dense", "seed{s}.npz", "p_dense_test"),
        ("L1_sparse", "l1_seed{s}.npz", "p_sparse_test"),
    ]:
        rows = []
        for seed in core.SEEDS:
            d = np.load(os.path.join(base, fname.format(s=seed)), allow_pickle=True)
            y = d["yte"]; p = d[key]
            row = {"seed": seed, "full_AUC": float(core.metrics_basic(y, p)["AUC"])}
            for c in COVERAGES:
                a, k = retained_auc(y, p, c)
                row[str(c)] = a
            rows.append(row)
        out["models"][model] = rows
    path = os.path.join(base, "margin_abstention.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    for model, rows in out["models"].items():
        print(model, {str(c): round(float(np.mean([r[str(c)] for r in rows])), 4)
                      for c in COVERAGES})
    print("saved ->", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["yelp", "amazon"])
    ap.add_argument("split", choices=["random", "user_disjoint"])
    args = ap.parse_args()
    main(args.dataset, args.split)
