# -*- coding: utf-8 -*-
"""Compare the validation-governed selection rule with simple alternatives."""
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


def evaluate(A, y, w, w0, typical_A):
    p = core.predict(A, w, w0)
    m = core.metrics_basic(y, p)
    b = core.audit_block(A, w, w0, y, p, typical_A=typical_A)
    return {"AUC": m["AUC"], "AP": m["AP"],
            "material_typical": b.get("material_median_typical", b["material_median"]),
            "top8_typical": b.get("top8_mass_median_typical", b["top8_mass_median"]),
            "n_effective": int(np.sum(np.abs(w) > 0.01))}


def main(dataset, split):
    ds = core.load_dataset(dataset)
    base = os.path.join(core.ROOT, "results", "revision", dataset, split)
    all_rows = {}
    for seed in core.SEEDS:
        j = json.load(open(os.path.join(base, f"seed{seed}.json")))
        z = np.load(os.path.join(base, f"seed{seed}.npz"), allow_pickle=True)
        pr = core.prepare(ds, seed, disjoint=(split == "user_disjoint"))
        centers, sigmas = core.fit_mfs(pr.Vtr, seed=seed)
        R = int(j["dense"]["selected"]["R_cap"])
        rb = core.build_rule_base(pr.Vtr, pr.ytr, centers, sigmas, R_cap=R)
        Ate = core.activations(pr.Vte, rb)
        typical_A = core.activations(np.median(pr.Vtr, axis=0).reshape(1, -1), rb)[0]
        cands = [c for c in j["sparse"]["candidates"] if "val" in c]
        W = z["candidate_W"]
        w0s = z["candidate_w0"]
        dense_auc = j["dense"]["selected"]["val"]["AUC"]
        dense_g = j["dense"]["selected"]["val"]["G_mean"]
        def pick(strategy):
            if strategy == "protocol":
                cfg = (j["sparse"]["selected"]["C"], j["sparse"]["selected"]["gamma"])
                return [i for i, c in enumerate(cands) if (c["C"], c["gamma"]) == cfg][0]
            if strategy == "val_auc":
                return max(range(len(cands)), key=lambda i: (cands[i]["val"]["AUC"],
                                                             -cands[i]["val_alert"]["material_median_typical"]))
            if strategy == "val_ap":
                return max(range(len(cands)), key=lambda i: (cands[i]["val"]["AP"],
                                                             -cands[i]["val_alert"]["material_median_typical"]))
            if strategy == "burden_only":
                return min(range(len(cands)), key=lambda i: (
                    cands[i]["val_alert"]["material_median_typical"],
                    cands[i]["n_effective"], -cands[i]["val"]["AUC"]))
            if strategy == "fixed_C1_g0":
                return [i for i, c in enumerate(cands) if c["C"] == 1.0 and c["gamma"] == 0.0][0]
            if strategy == "fixed_C01_g0":
                return [i for i, c in enumerate(cands) if c["C"] == 0.1 and c["gamma"] == 0.0][0]
            raise ValueError(strategy)
        row = {}
        for strat in ["protocol", "val_auc", "val_ap", "burden_only", "fixed_C1_g0", "fixed_C01_g0"]:
            i = pick(strat)
            c = cands[i]
            row[strat] = {"C": c["C"], "gamma": c["gamma"],
                          **evaluate(Ate, pr.yte, W[i], float(w0s[i]), typical_A)}
        all_rows[str(seed)] = row
    # aggregate
    summary = {}
    for strat in ["protocol", "val_auc", "val_ap", "burden_only", "fixed_C1_g0", "fixed_C01_g0"]:
        summary[strat] = {}
        for k in ["AUC", "AP", "material_typical", "top8_typical", "n_effective"]:
            vals = [all_rows[str(s)][strat][k] for s in core.SEEDS]
            summary[strat][k] = [round(float(np.mean(vals)), 4),
                                 round(float(np.std(vals)), 4)]
    out = {"dataset": dataset, "split": split, "per_seed": all_rows,
           "summary": summary}
    path = os.path.join(base, "selection_ablation.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("saved ->", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["yelp", "amazon"])
    ap.add_argument("split", choices=["random", "user_disjoint"])
    args = ap.parse_args()
    main(args.dataset, args.split)
