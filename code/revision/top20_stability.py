# -*- coding: utf-8 -*-
"""Top-20 semantic signature overlap under the revised dense heads."""
import argparse
import itertools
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
    base = os.path.join(core.ROOT, "results", "revision", dataset, split)
    sets = {}
    for seed in core.SEEDS:
        j = json.load(open(os.path.join(base, f"seed{seed}.json")))
        z = np.load(os.path.join(base, f"seed{seed}.npz"), allow_pickle=True)
        pr = core.prepare(ds, seed, disjoint=(split == "user_disjoint"))
        centers, sigmas = core.fit_mfs(pr.Vtr, seed=seed)
        R = int(j["dense"]["selected"]["R_cap"])
        rb = core.build_rule_base(pr.Vtr, pr.ytr, centers, sigmas, R_cap=R)
        Atr = core.activations(pr.Vtr, rb)
        w = z["dense_w"]
        importance = np.abs(w) * Atr.mean(axis=0)
        top = np.argsort(-importance)[:20]
        mem = np.exp(-0.5 * ((pr.Vtr[:, :, None] - rb.centers[None])
                             / rb.sigmas_eff[None]) ** 2)
        modal = mem.argmax(axis=2)
        modal_term = np.array([np.bincount(modal[:, f], minlength=3).argmax()
                               for f in range(modal.shape[1])])
        names = j["features"]["names"]
        s = set()
        for r in top:
            for f in range(len(names)):
                if rb.antes[r, f] != modal_term[f]:
                    s.add((names[f], int(rb.antes[r, f])))
        sets[seed] = s
    vals = []
    for a, b in itertools.combinations(core.SEEDS, 2):
        vals.append(len(sets[a] & sets[b]) / len(sets[a] | sets[b]))
    out = {"dataset": dataset, "split": split,
           "mean_offdiag": round(float(np.mean(vals)), 4),
           "min": round(float(np.min(vals)), 4),
           "max": round(float(np.max(vals)), 4),
           "pairs": {f"{a}-{b}": round(len(sets[a] & sets[b]) /
                                       len(sets[a] | sets[b]), 4)
                     for a, b in itertools.combinations(core.SEEDS, 2)}}
    path = os.path.join(base, "top20_stability.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["yelp", "amazon"])
    ap.add_argument("split", choices=["random", "user_disjoint"])
    args = ap.parse_args()
    main(args.dataset, args.split)
