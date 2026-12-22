# -*- coding: utf-8 -*-
"""Canonical cross-seed rule-identity stability for the revised results.

Reads results/revision/<dataset>/<split>/seed*.json and .npz, rebuilds the
deterministic rule base, and compares effective rule sets as unordered sets of
(feature, term) literals.  Also reports the old order-sensitive string view.

Usage:
    python code/revision/stability.py yelp random
    python code/revision/stability.py yelp user_disjoint
    python code/revision/stability.py amazon random
"""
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


def sig_set(antes, names, weights, threshold=0.01, restrict=None):
    out = set()
    for r in np.where(np.abs(weights) > threshold)[0]:
        lits = []
        for f, name in enumerate(names):
            if restrict is not None and name not in restrict:
                continue
            lits.append(f"{name}:{int(antes[r, f])}")
        out.add(frozenset(lits))
    return out


def raw_string_set(antes, names, weights, threshold=0.01):
    # The submitted code's order-sensitive serialization.
    out = set()
    for r in np.where(np.abs(weights) > threshold)[0]:
        out.add(";".join(f"{names[f]}:{int(antes[r, f])}"
                         for f in range(len(names))))
    return out


def jac(a, b):
    return len(a & b) / len(a | b) if (a or b) else 0.0


def main(dataset, split):
    dset = core.load_dataset(dataset)
    respath = os.path.join(core.ROOT, "results", "revision", dataset, split)
    seeds = core.SEEDS
    per = {}
    for seed in seeds:
        j = json.load(open(os.path.join(respath, f"seed{seed}.json")))
        z = np.load(os.path.join(respath, f"seed{seed}.npz"), allow_pickle=True)
        pr = core.prepare(dset, seed, disjoint=(split == "user_disjoint"))
        centers, sigmas = core.fit_mfs(pr.Vtr, seed=seed)
        R = int(j["dense"]["selected"]["R_cap"])
        rb = core.build_rule_base(pr.Vtr, pr.ytr, centers, sigmas, R_cap=R)
        names = j["features"]["names"]
        per[seed] = {
            "names": names,
            "features": set(names),
            "antes": rb.antes,
            "dense": z["dense_w"],
            "sparse": z["sparse_w"],
        }
    common = set.intersection(*[v["features"] for v in per.values()])
    out = {
        "dataset": dataset, "split": split, "seeds": seeds,
        "common_features": sorted(common), "n_common_features": len(common),
        "naive_string": {}, "identical_feature_pairs": [],
        "aligned_common": {}, "unconditional": {},
    }
    for model in ("dense", "sparse"):
        sets = {s: sig_set(per[s]["antes"], per[s]["names"], per[s][model])
                for s in seeds}
        raw = {s: raw_string_set(per[s]["antes"], per[s]["names"], per[s][model])
               for s in seeds}
        vals = [jac(raw[a], raw[b]) for a, b in itertools.combinations(seeds, 2)]
        out["naive_string"][model] = {
            "mean": round(float(np.mean(vals)), 6),
            "max": round(float(np.max(vals)), 6),
        }
        vals = [jac(sets[a], sets[b]) for a, b in itertools.combinations(seeds, 2)]
        out["unconditional"][model] = {
            "mean": round(float(np.mean(vals)), 6),
            "max": round(float(np.max(vals)), 6),
        }
        aligned = {s: sig_set(per[s]["antes"], per[s]["names"], per[s][model],
                              restrict=common)
                   for s in seeds}
        vals = [jac(aligned[a], aligned[b])
                for a, b in itertools.combinations(seeds, 2)]
        out["aligned_common"][model] = {
            "mean": round(float(np.mean(vals)), 6),
            "min": round(float(np.min(vals)), 6),
            "max": round(float(np.max(vals)), 6),
            "pairs": {f"{a}-{b}": round(jac(aligned[a], aligned[b]), 6)
                      for a, b in itertools.combinations(seeds, 2)},
        }
    for a, b in itertools.combinations(seeds, 2):
        if per[a]["features"] == per[b]["features"]:
            out["identical_feature_pairs"].append({
                "pair": f"{a}-{b}",
                "dense": round(jac(
                    sig_set(per[a]["antes"], per[a]["names"], per[a]["dense"]),
                    sig_set(per[b]["antes"], per[b]["names"], per[b]["dense"])), 6),
                "sparse": round(jac(
                    sig_set(per[a]["antes"], per[a]["names"], per[a]["sparse"]),
                    sig_set(per[b]["antes"], per[b]["names"], per[b]["sparse"])), 6),
            })
    path = os.path.join(respath, "stability.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in
                      ["common_features", "naive_string", "unconditional",
                       "aligned_common", "identical_feature_pairs"]},
                     indent=2, ensure_ascii=False))
    print("saved ->", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["yelp", "amazon"])
    ap.add_argument("split", choices=["random", "user_disjoint"])
    args = ap.parse_args()
    main(args.dataset, args.split)
