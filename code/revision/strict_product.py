# -*- coding: utf-8 -*-
"""Strict product t-norm sensitivity with log-sum-exp normalized firing strengths.

This tests Reviewer 1's alternative (base-width product, not the 4x effective
width).  Rule base is learned at the base width, and activations are
normalized across rules after a log-sum-exp stabilization.

Usage:
    python code/revision/strict_product.py yelp 42 random
    python code/revision/strict_product.py amazon 42 random
"""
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


def normalized_product(V, rb):
    n, F = V.shape
    R = rb.antes.shape[0]
    logA = np.empty((n, R), dtype=np.float64)
    fidx = np.arange(F)
    for r in range(R):
        a = rb.antes[r]
        z = (V - rb.centers[fidx, a]) / rb.sigmas_base[fidx, a]
        logA[:, r] = -0.5 * (z * z).sum(axis=1)
    m = logA.max(axis=1, keepdims=True)
    A = np.exp(logA - m)
    A /= A.sum(axis=1, keepdims=True)
    return A


def main(dataset, seed, split):
    ds = core.load_dataset(dataset)
    pr = core.prepare(ds, seed, disjoint=(split == "user_disjoint"))
    centers, sigmas = core.fit_mfs(pr.Vtr, seed=seed)
    # strict product: rule base at base width, activations product at base width
    main_path = os.path.join(core.ROOT, "results", "revision", dataset, split,
                             f"seed{seed}.json")
    R_cap = 2000
    if os.path.exists(main_path):
        R_cap = int(json.load(open(main_path))["dense"]["selected"]["R_cap"])
    rb = core.build_rule_base(pr.Vtr, pr.ytr, centers, sigmas, R_cap=R_cap,
                              width_multiplier=1.0)
    Atr = normalized_product(pr.Vtr, rb)
    Ava = normalized_product(pr.Vva, rb)
    Ate = normalized_product(pr.Vte, rb)
    # extended C grid for this sensitivity only (wider than the main dense grid)
    best = None
    for C in [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]:
        clf = core.fit_dense_head(Atr, pr.ytr, C=C, seed=seed)
        pva = core.predict(Ava, clf.coef_[0], float(clf.intercept_[0]))
        auc = core.metrics_basic(pr.yva, pva)["AUC"]
        if best is None or auc > best["val_AUC"]:
            best = {"C": C, "val_AUC": auc, "clf": clf}
    pte = core.predict(Ate, best["clf"].coef_[0],
                       float(best["clf"].intercept_[0]))
    out = {
        "dataset": pr.dataset, "seed": seed, "split": split,
        "variant": "strict product at base width; log-sum-exp normalized firing strengths",
        "selected_C": best["C"], "val_AUC": best["val_AUC"],
        "test": core.metrics_basic(pr.yte, pte),
        "n_rules": int(rb.antes.shape[0]),
        "note": "sensitivity only; rule base learned at base width (not the 4x effective width)",
    }
    outdir = os.path.join(core.ROOT, "results", "revision", dataset, split)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"strict_product_seed{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["yelp", "amazon"])
    ap.add_argument("seed", type=int)
    ap.add_argument("split", choices=["random", "user_disjoint"])
    args = ap.parse_args()
    main(args.dataset, args.seed, args.split)
