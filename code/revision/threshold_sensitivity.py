# -*- coding: utf-8 -*-
"""Audit-threshold and display-size sensitivity for the selected sparse head."""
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

TAUS = [0.001, 0.005, 0.01, 0.02, 0.05]
KS = [4, 8, 16]


def main(dataset, split):
    ds = core.load_dataset(dataset)
    base = os.path.join(core.ROOT, "results", "revision", dataset, split)
    rows = []
    for seed in core.SEEDS:
        j = json.load(open(os.path.join(base, f"seed{seed}.json")))
        z = np.load(os.path.join(base, f"seed{seed}.npz"), allow_pickle=True)
        pr = core.prepare(ds, seed, disjoint=(split == "user_disjoint"))
        centers, sigmas = core.fit_mfs(pr.Vtr, seed=seed)
        R = int(j["dense"]["selected"]["R_cap"])
        rb = core.build_rule_base(pr.Vtr, pr.ytr, centers, sigmas, R_cap=R)
        Ate = core.activations(pr.Vte, rb)
        typical_A = core.activations(np.median(pr.Vtr, axis=0).reshape(1, -1), rb)[0]
        w = z["sparse_w"]; w0 = float(z["sparse_w0"])
        p = core.predict(Ate, w, w0)
        alert = p > 0.5
        contrib = (Ate[alert] - typical_A[None, :]) * w
        abs_c = np.abs(contrib)
        row = {"seed": seed, "n_alerts": int(alert.sum())}
        for tau in TAUS:
            row[f"m_{tau}"] = float(np.median((abs_c > tau).sum(axis=1)))
        denom = np.maximum(abs_c.sum(axis=1), 1e-12)
        for k in KS:
            top = np.partition(abs_c, -k, axis=1)[:, -k:].sum(axis=1)
            row[f"top{k}"] = float(np.median(top / denom))
        rows.append(row)
    summary = {}
    for tau in TAUS:
        summary[f"m_{tau}"] = round(float(np.mean([r[f"m_{tau}"] for r in rows])), 4)
    for k in KS:
        summary[f"top{k}"] = round(float(np.mean([r[f"top{k}"] for r in rows])), 4)
    out = {"dataset": dataset, "split": split, "per_seed": rows, "summary": summary}
    path = os.path.join(base, "threshold_sensitivity.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["yelp", "amazon"])
    ap.add_argument("split", choices=["random", "user_disjoint"])
    args = ap.parse_args()
    main(args.dataset, args.split)
