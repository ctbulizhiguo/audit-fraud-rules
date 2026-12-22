# -*- coding: utf-8 -*-
"""Same-input L1 logistic control, with AUC/AP and per-seed scores.

Usage:
    python code/revision/run_l1.py yelp 42 random
    python code/revision/run_l1.py yelp 42 user_disjoint
    python code/revision/run_l1.py amazon 42 random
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
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from revision import core  # noqa: E402

C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def main(dataset, seed, split):
    ds = core.load_dataset(dataset)
    pr = core.prepare(ds, seed, disjoint=(split == "user_disjoint"))
    mu = pr.Vtr.mean(axis=0)
    sd = pr.Vtr.std(axis=0)
    sd[sd == 0] = 1.0
    Ztr, Zva, Zte = ((m - mu) / sd for m in (pr.Vtr, pr.Vva, pr.Vte))
    dense = LogisticRegression(class_weight="balanced", max_iter=3000, C=1.0).fit(Ztr, pr.ytr)
    pva_d = dense.predict_proba(Zva)[:, 1]
    pte_d = dense.predict_proba(Zte)[:, 1]
    dense_val = core.metrics_basic(pr.yva, pva_d)
    dense_test = core.metrics_basic(pr.yte, pte_d)
    candidates = []
    for C in C_GRID:
        cal = LogisticRegression(penalty="l1", solver="liblinear",
                                 class_weight="balanced", max_iter=3000, C=C,
                                 intercept_scaling=100, random_state=seed).fit(Ztr, pr.ytr)
        w = cal.coef_[0]
        w0 = float(cal.intercept_[0])
        pva = core.predict(Zva, w, w0)
        pte = core.predict(Zte, w, w0)
        m = core.metrics_basic(pr.yva, pva)
        alert = pva > 0.5
        if alert.any():
            mat = float(np.median((np.abs(Zva[alert] * w) > 0.01).sum(axis=1)))
        else:
            mat = 0.0
        candidates.append({
            "C": C,
            "val": {k: m[k] for k in ("AUC", "AP", "F1_macro", "G_mean")},
            "material_median": mat,
            "n_effective": int(np.sum(np.abs(w) > 0.01)),
            "n_nonzero": int(np.sum(w != 0)),
            "_w": w, "_w0": w0, "_pte": pte,
        })
    feasible = [c for c in candidates
                if c["val"]["AUC"] >= dense_val["AUC"] - 0.005
                and c["val"]["G_mean"] >= dense_val["G_mean"] - 0.02]
    pool = feasible if feasible else candidates
    if feasible:
        chosen = min(pool, key=lambda c: (c["material_median"], c["n_effective"],
                                          -c["val"]["AUC"], -c["val"]["G_mean"], c["C"]))
    else:
        chosen = min(pool, key=lambda c: (-c["val"]["AUC"], -c["val"]["G_mean"],
                                          c["material_median"], c["n_effective"], c["C"]))
    pte = chosen["_pte"]
    out = {
        "dataset": pr.dataset, "seed": seed, "split": split,
        "protocol": {"C_grid": C_GRID, "selection": "same feasibility/order as sparse FIS, feature terms"},
        "split_audit": pr.split_audit,
        "features": {"top8": pr.top8.tolist(), "top4": pr.top4.tolist(),
                     "keep": pr.keep.tolist(), "names": pr.feature_names},
        "dense": {"val": {k: dense_val[k] for k in ("AUC", "AP", "F1_macro", "G_mean")},
                  "test": {k: dense_test[k] for k in ("AUC", "AP", "F1_macro", "G_mean")},
                  "n_effective": int(np.sum(np.abs(dense.coef_[0]) > 0.01))},
        "sparse": {"selected": {"C": chosen["C"], "val": chosen["val"],
                                "material_median": chosen["material_median"],
                                "n_effective": chosen["n_effective"],
                                "n_nonzero": chosen["n_nonzero"]},
                   "fallback": not bool(feasible),
                   "n_feasible": len(feasible),
                   "test": {k: core.metrics_basic(pr.yte, pte)[k] for k in
                            ("AUC", "AP", "F1_macro", "G_mean", "precision", "recall",
                             "n_alerts", "alert_share")},
                   "candidates": [{k: v for k, v in c.items() if k not in ("_w", "_w0", "_pte")}
                                  for c in candidates]},
    }
    outdir = os.path.join(core.ROOT, "results", "revision", dataset, split)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"l1_seed{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    np.savez_compressed(os.path.join(outdir, f"l1_seed{seed}.npz"),
                        yte=pr.yte, p_dense_test=pte_d,
                        p_sparse_test=pte,
                        sparse_w=chosen["_w"], sparse_w0=chosen["_w0"])
    print(json.dumps({"dataset": dataset, "seed": seed, "split": split,
                      "dense": {"AUC": dense_test["AUC"], "AP": dense_test["AP"]},
                      "sparse": {"C": chosen["C"],
                                 "AUC": out["sparse"]["test"]["AUC"],
                                 "AP": out["sparse"]["test"]["AP"],
                                 "material_median": chosen["material_median"],
                                 "fallback": not bool(feasible)}},
                     indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["yelp", "amazon"])
    ap.add_argument("seed", type=int)
    ap.add_argument("split", choices=["random", "user_disjoint"])
    args = ap.parse_args()
    main(args.dataset, args.seed, args.split)
