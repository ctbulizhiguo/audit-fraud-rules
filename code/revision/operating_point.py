# -*- coding: utf-8 -*-
"""Alert-volume, precision@budget and total display load under the typical reference.

Usage:
    python code/revision/operating_point.py yelp random
    python code/revision/operating_point.py yelp user_disjoint
    python code/revision/operating_point.py amazon random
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


def main(dataset, split):
    ds = core.load_dataset(dataset)
    d = os.path.join(core.ROOT, "results", "revision", dataset, split)
    seeds = core.SEEDS
    out = {"dataset": dataset, "split": split, "seeds": seeds, "points": {}}
    for seed in seeds:
        j = json.load(open(os.path.join(d, f"seed{seed}.json")))
        z = np.load(os.path.join(d, f"seed{seed}.npz"), allow_pickle=True)
        pr = core.prepare(ds, seed, disjoint=(split == "user_disjoint"))
        centers, sigmas = core.fit_mfs(pr.Vtr, seed=seed)
        R = int(j["dense"]["selected"]["R_cap"])
        rb = core.build_rule_base(pr.Vtr, pr.ytr, centers, sigmas, R_cap=R)
        Ate = core.activations(pr.Vte, rb)
        typical_A = core.activations(np.median(pr.Vtr, axis=0).reshape(1, -1), rb)[0]
        # modal terms for display load
        mem = np.exp(-0.5 * ((pr.Vtr[:, :, None] - rb.centers[None])
                             / rb.sigmas_eff[None]) ** 2)
        modal = mem.argmax(axis=2)
        modal_term = np.array([np.bincount(modal[:, f], minlength=3).argmax()
                               for f in range(modal.shape[1])])
        atop = (rb.antes != modal_term[None, :]).sum(axis=1)
        y = pr.yte
        n = len(y)
        for model, key in (("dense", "dense_w"), ("sparse", "sparse_w")):
            w = z[key]
            w0 = float(z[f"{model}_w0"])
            p = core.predict(Ate, w, w0)
            contrib = (Ate - typical_A[None, :]) * w
            material = np.abs(contrib) > 0.01
            terms = material @ atop
            order = np.argsort(-p, kind="mergesort")
            points = {
                "score_0.5": p > 0.5,
                "base_rate": np.zeros(n, dtype=bool),
                "top_1pct": np.zeros(n, dtype=bool),
                "top_5pct": np.zeros(n, dtype=bool),
            }
            points["base_rate"][order[:int(round(y.mean() * n))]] = True
            points["top_1pct"][order[:int(np.ceil(0.01 * n))]] = True
            points["top_5pct"][order[:int(np.ceil(0.05 * n))]] = True
            for name, mask in points.items():
                k = int(mask.sum())
                if k == 0:
                    rec = {"n_alerts": 0, "per_1000": 0.0, "precision": 0.0,
                           "recall": 0.0, "terms_median": 0.0,
                           "terms_mean": 0.0, "total_terms_per_1000": 0.0}
                else:
                    rec = {
                        "n_alerts": k,
                        "per_1000": round(1000 * k / n, 2),
                        "precision": round(float(y[mask].mean()), 4),
                        "recall": round(float(y[mask].sum() / y.sum()), 4),
                        "terms_median": round(float(np.median(terms[mask])), 2),
                        "terms_mean": round(float(terms[mask].mean()), 2),
                        "total_terms_per_1000": round(
                            1000 * float(terms[mask].sum()) / n, 1),
                    }
                out["points"].setdefault(model, {}).setdefault(name, []).append(rec)
    # averages over seeds
    summary = {}
    for model in ("dense", "sparse"):
        summary[model] = {}
        for point in ("score_0.5", "base_rate", "top_1pct", "top_5pct"):
            rows = out["points"][model][point]
            summary[model][point] = {
                k: round(float(np.mean([r[k] for r in rows])), 4)
                for k in rows[0]
            }
    out["summary"] = summary
    path = os.path.join(d, "operating_point.json")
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
