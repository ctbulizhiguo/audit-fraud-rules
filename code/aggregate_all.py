# -*- coding: utf-8 -*-
"""Equal-coverage table for all models with per-sample scores.

Reads results/scores_5seed/fis_seed*.npz (FIS, LR, HGB, envelope) and
interp_seed*.npz (DT, GAM) and reports:
  - full-coverage AUC (mean±std over seeds)
  - retained-set AUC at 50% coverage under each model's own margin
  - DeLong FIS vs DT / GAM

Usage: python revision/scripts/aggregate_all.py
"""
import glob
import json
import os

import numpy as np

ROOT = os.getcwd()
DIR = os.path.join(ROOT, "results", "scores_5seed")
SEEDS = [42, 7, 123, 2024, 555]


def auc(y, p):
    y = np.asarray(y, int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    order = np.argsort(p, kind="mergesort")
    sa = np.asarray(p)[order]
    ranks = np.empty(len(p))
    i = 0
    while i < len(sa):
        j = i
        while j + 1 < len(sa) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def retained(y, p, cov):
    margin = np.abs(np.asarray(p) - 0.5)
    order = np.argsort(-margin, kind="mergesort")
    k = max(1, int(round(cov * len(y))))
    keep = order[:k]
    return auc(y[keep], p[keep])


def main():
    from paired_auc_delong import delong_test

    rows = {}
    delong = {"DT": [], "GAM": []}
    for s in SEEDS:
        a = np.load(os.path.join(DIR, f"fis_seed{s}.npz"))
        b = np.load(os.path.join(DIR, f"interp_seed{s}.npz"))
        assert np.array_equal(a["yte"], b["yte"]), f"split mismatch seed {s}"
        y = a["yte"]
        models = {
            "FIS": a["p_fis"],
            "FIS+Env": a["cent"],
            "LR": a["p_lr"],
            "HGB": a["p_hgb"],
            "DT": b["p_dt"],
            "GAM": b["p_gam"],
        }
        for k, p in models.items():
            rows.setdefault(k, {"full": [], "half": []})
            rows[k]["full"].append(auc(y, p))
            rows[k]["half"].append(retained(y, p, 0.5))
        # envelope U at 50% coverage
        order = np.argsort(a["U"], kind="mergesort")
        k = len(y) // 2
        keep = order[:k]
        rows.setdefault("FIS+Env (U)", {"full": [], "half": []})
        rows["FIS+Env (U)"]["full"].append(auc(y, a["cent"]))
        rows["FIS+Env (U)"]["half"].append(auc(y[keep], a["cent"][keep]))

        for name, p in [("DT", b["p_dt"]), ("GAM", b["p_gam"])]:
            aucs, z, pv, se = delong_test(y, a["p_fis"], p)
            delong[name].append((float(aucs[0] - aucs[1]), float(pv)))

    print(f"{'model':14s} {'full AUC':>16s} {'AUC@50%':>16s}")
    table = {}
    for k, v in rows.items():
        full = np.array(v["full"])
        half = np.array(v["half"])
        print(f"{k:14s} {full.mean():.4f}±{full.std():.4f}   "
              f"{half.mean():.4f}±{half.std():.4f}")
        table[k] = {"full": [round(full.mean(), 4), round(full.std(), 4)],
                    "half": [round(half.mean(), 4), round(half.std(), 4)]}

    print("\nDeLong FIS vs baseline (per seed)")
    for k, v in delong.items():
        arr = np.array(v)
        print(f"  {k:4s} mean delta {arr[:,0].mean():+.4f}  "
              f"p-values {[round(x,4) for x in arr[:,1]]}")

    out = os.path.join(DIR, "equal_coverage_all.json")
    json.dump({"table": table,
               "delong": {k: [[round(a,4), round(b,4)] for a,b in v]
                          for k, v in delong.items()}},
              open(out, "w"), indent=2)
    print("saved ->", out)


if __name__ == "__main__":
    main()
