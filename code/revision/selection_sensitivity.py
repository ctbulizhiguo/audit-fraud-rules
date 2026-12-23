# -*- coding: utf-8 -*-
"""Validation-only selection sensitivity over tolerance pairs (revised protocol)."""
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

AUC_TOL = [0.0, 0.005, 0.01]
G_TOL = [0.01, 0.02, 0.05]


def choose(cands, dense_auc, dense_g, auc_tol, g_tol):
    eligible = [c for c in cands if "val" in c
                and c.get("solver_fit", {}).get("converged", True)]
    if not eligible:
        raise RuntimeError("No converged candidates available")
    feasible = [c for c in eligible
                if c["val"]["AUC"] >= dense_auc - auc_tol
                and c["val"]["G_mean"] >= dense_g - g_tol]
    pool = feasible if feasible else eligible
    if feasible:
        chosen = min(pool, key=lambda c: (
            c["val_alert"]["material_median_typical"], c["n_effective"],
            -c["val"]["AUC"], -c["val"]["G_mean"], c["gamma"], c["C"]))
    else:
        chosen = min(pool, key=lambda c: (
            -c["val"]["AUC"], -c["val"]["G_mean"],
            c["val_alert"]["material_median_typical"], c["n_effective"],
            c["gamma"], c["C"]))
    return chosen, bool(feasible)


def main(dataset, split):
    base = os.path.join(core.ROOT, "results", "revision", dataset, split)
    seeds = core.SEEDS
    per_seed = {}
    totals = {"recovered": 0, "fallback": 0, "n": 0}
    for seed in seeds:
        d = json.load(open(os.path.join(base, f"seed{seed}.json")))
        cands = d["sparse"]["candidates"]
        dense_auc = d["dense"]["selected"]["val"]["AUC"]
        dense_g = d["dense"]["selected"]["val"]["G_mean"]
        base_cfg = (d["sparse"]["selected"]["C"], d["sparse"]["selected"]["gamma"])
        rec = 0; fb = 0; rows = []
        for at in AUC_TOL:
            for gt in G_TOL:
                chosen, feasible = choose(cands, dense_auc, dense_g, at, gt)
                cfg = (chosen["C"], chosen["gamma"])
                recovered = cfg == base_cfg
                rec += int(recovered); fb += int(not feasible)
                rows.append({"auc_tol": at, "g_tol": gt,
                             "chosen": {"C": cfg[0], "gamma": cfg[1]},
                             "baseline_recovered": recovered,
                             "fallback": not feasible})
        per_seed[str(seed)] = {"recovered": rec, "fallback": fb, "rows": rows}
        totals["recovered"] += rec; totals["fallback"] += fb; totals["n"] += 9
    out = {"dataset": dataset, "split": split, "seeds": seeds,
           "totals": totals, "per_seed": per_seed}
    path = os.path.join(base, "selection_sensitivity.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps({"totals": totals,
                      "per_seed": {k: {kk: v[kk] for kk in ("recovered", "fallback")}
                                   for k, v in per_seed.items()}},
                     indent=2, ensure_ascii=False))
    print("saved ->", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["yelp", "amazon"])
    ap.add_argument("split", choices=["random", "user_disjoint"])
    args = ap.parse_args()
    main(args.dataset, args.split)
