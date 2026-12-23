# -*- coding: utf-8 -*-
"""Revised ablations under the effective-width protocol (random split).

Produces: Table-3 style ablations (no graph, rule caps, centroid, strict
product) and Table-4 style per-graph removals with reselected k16.

Usage:
    python code/revision/ablation_revision.py yelp 42 random
    python code/revision/ablation_revision.py amazon 42 random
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
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from revision import core  # noqa: E402


def pbc(a, b):
    return core._pbc(a, b)


def build_xg(ds, X, top8, top4):
    feats = []
    for A in ds.graph_matrices:
        deg = np.asarray(A.sum(axis=1)).ravel()
        logdeg = np.log1p(deg)
        inv = np.where(deg > 0, 1.0 / np.where(deg > 0, deg, 1.0), 0.0)
        nb = A.dot(X[:, top4]) * inv[:, None]
        feats.append(logdeg)
        feats.extend([nb[:, j] for j in range(4)])
    return np.column_stack([X[:, top8]] + feats)


def fit_eval(Vtr, ytr, Vte, yte, C, R, seed):
    centers, sigmas = core.fit_mfs(Vtr, seed=seed)
    rb = core.build_rule_base(Vtr, ytr, centers, sigmas, R_cap=R)
    Atr = core.activations(Vtr, rb)
    Ate = core.activations(Vte, rb)
    clf = core.fit_dense_head(Atr, ytr, C=C, seed=seed)
    p = core.predict(Ate, clf.coef_[0], float(clf.intercept_[0]))
    return core.metrics_basic(yte, p), rb, Atr


def homophily(A, tr, ytr):
    E = A[tr][:, tr].tocoo()
    keep = E.row != E.col
    row, col = E.row[keep], E.col[keep]
    w = np.asarray(E.data[keep], float)
    obs = float(np.dot(w, ytr[row] == ytr[col]) / w.sum())
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    null = (n1 * (n1 - 1) + n0 * (n0 - 1)) / (len(ytr) * (len(ytr) - 1))
    return obs, null


def main(dataset, seed, split):
    ds = core.load_dataset(dataset)
    pr = core.prepare(ds, seed, disjoint=(split == "user_disjoint"))
    mainj = json.load(open(os.path.join(core.ROOT, "results", "revision",
                                        dataset, split, f"seed{seed}.json")))
    C = mainj["dense"]["selected"]["C"]
    R = mainj["dense"]["selected"]["R_cap"]
    out = {"dataset": dataset, "seed": seed, "split": split,
           "full": {"C": C, "R_cap": R,
                    "AUC": mainj["dense"]["test"]["AUC"],
                    "AP": mainj["dense"]["test"]["AP"]}}
    # rebuild standardized raw X for feature-pool ablations
    X = ds.X.copy()
    if ds.standardize:
        mu = X[pr.tr].mean(axis=0); sd = X[pr.tr].std(axis=0); sd[sd == 0] = 1.0
        X = (X - mu) / sd
    XG = build_xg(ds, X, pr.top8, pr.top4)

    # no graph: top16 raw features (train only)
    cor = np.array([abs(pbc(X[pr.tr, f], pr.ytr)) for f in range(X.shape[1])])
    keep_raw = np.argsort(-cor)[:16]
    m, _, _ = fit_eval(X[pr.tr][:, keep_raw], pr.ytr, X[pr.te][:, keep_raw], pr.yte, C, R, seed)
    out["no_graph"] = {"AUC": m["AUC"], "AP": m["AP"], "keep": keep_raw.tolist()}

    # rule caps: same features, selected C
    caps = {}
    for cap in [1000, 500, 200]:
        m, _, _ = fit_eval(pr.Vtr, pr.ytr, pr.Vte, pr.yte, C, cap, seed)
        caps[str(cap)] = {"AUC": m["AUC"], "AP": m["AP"]}
    out["rule_caps"] = caps

    # centroid / consequent voting with raw support consequent
    centers, sigmas = core.fit_mfs(pr.Vtr, seed=seed)
    rb = core.build_rule_base(pr.Vtr, pr.ytr, centers, sigmas, R_cap=R)
    Ate = core.activations(pr.Vte, rb)
    c = rb.n1 / np.maximum(rb.support, 1)
    p = (Ate @ c) / np.maximum(Ate.sum(axis=1), 1e-12)
    m = core.metrics_basic(pr.yte, p)
    out["centroid"] = {"AUC": m["AUC"], "AP": m["AP"]}

    # strict product sensitivity (random split; requires strict_product.py to run first)
    spath = os.path.join(core.ROOT, "results", "revision", dataset, split,
                         f"strict_product_seed{seed}.json")
    if split == "random":
        if not os.path.exists(spath):
            raise FileNotFoundError(
                f"Missing {spath}; run strict_product.py {dataset} {seed} random before ablation_revision.py"
            )
        s = json.load(open(spath))
        out["strict_product"] = {"AUC": s["test"]["AUC"], "AP": s["test"]["AP"],
                                 "C": s["selected_C"]}

    # per-graph removal: delete the 5 graph columns, reselect k16 from remaining 18
    graph_ranges = [range(8, 13), range(13, 18), range(18, 23)]
    per = {}
    for tag, rg, A in zip(ds.graph_tags, graph_ranges, ds.graph_matrices):
        cols = [c for c in range(XG.shape[1]) if c not in rg]
        Xsub = XG[:, cols]
        cg = np.array([abs(pbc(Xsub[pr.tr, f], pr.ytr)) for f in range(Xsub.shape[1])])
        keep = np.argsort(-cg)[:16]
        m, _, _ = fit_eval(Xsub[pr.tr][:, keep], pr.ytr,
                           Xsub[pr.te][:, keep], pr.yte, C, R, seed)
        h, h0 = homophily(A, pr.tr, pr.ytr)
        per[tag] = {"AUC": m["AUC"], "AP": m["AP"],
                    "delta_AUC": out["full"]["AUC"] - m["AUC"],
                    "h": h, "h0": h0, "keep": keep.tolist(),
                    "n_keep_graph": int(sum(1 for j in keep if cols[j] >= 8))}
    out["per_graph"] = per
    path = os.path.join(core.ROOT, "results", "revision", dataset, split,
                        f"ablation_seed{seed}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["yelp", "amazon"])
    ap.add_argument("seed", type=int)
    ap.add_argument("split", choices=["random", "user_disjoint"])
    args = ap.parse_args()
    main(args.dataset, args.seed, args.split)
