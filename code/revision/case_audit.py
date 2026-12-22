# -*- coding: utf-8 -*-
"""Deterministic example alerts under the typical-profile reference."""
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


def summarise(A, w, w0, typical_A, tau=0.01):
    contrib = (A - typical_A[None, :]) * w
    ref = w0 + float(np.dot(typical_A, w))
    material = (np.abs(contrib) > tau).sum(axis=1)
    pos5 = np.partition(contrib, -5, axis=1)[:, -5:]
    neg3 = np.partition(contrib, 2, axis=1)[:, :3]
    shown = np.where(pos5 > 1e-3, pos5, 0.0).sum(axis=1)
    shown += np.where(neg3 < -1e-3, neg3, 0.0).sum(axis=1)
    logit = ref + contrib.sum(axis=1)
    residual = np.abs(logit - ref - shown)
    return contrib, ref, material, residual


def main(dataset, seed=42):
    ds = core.load_dataset(dataset)
    base = os.path.join(core.ROOT, "results", "revision", dataset, "random")
    j = json.load(open(os.path.join(base, f"seed{seed}.json")))
    z = np.load(os.path.join(base, f"seed{seed}.npz"), allow_pickle=True)
    pr = core.prepare(ds, seed, disjoint=False)
    centers, sigmas = core.fit_mfs(pr.Vtr, seed=seed)
    R = int(j["dense"]["selected"]["R_cap"])
    rb = core.build_rule_base(pr.Vtr, pr.ytr, centers, sigmas, R_cap=R)
    Ate = core.activations(pr.Vte, rb)
    typical_A = core.activations(np.median(pr.Vtr, axis=0).reshape(1, -1), rb)[0]
    src = {}
    for head in ["dense", "sparse"]:
        w = z[f"{head}_w"]; w0 = float(z[f"{head}_w0"])
        p = core.predict(Ate, w, w0)
        contrib, ref, material, residual = summarise(Ate, w, w0, typical_A)
        src[head] = {"w": w, "w0": w0, "p": p, "contrib": contrib,
                     "ref": ref, "material": material, "residual": residual}
    alert = src["sparse"]["p"] > 0.5
    idx = np.where(alert)[0]
    counts = src["sparse"]["material"]
    med_count = float(np.median(counts[alert]))
    med_p = float(np.median(src["sparse"]["p"][alert]))
    typical = min(idx, key=lambda i: (abs(counts[i] - med_count),
                                      abs(src["sparse"]["p"][i] - med_p), int(pr.te[i])))
    borderline = min(idx, key=lambda i: (abs(src["sparse"]["p"][i] - 0.5), int(pr.te[i])))
    pos_idx = np.where(alert & (pr.yte == 1))[0]
    if len(pos_idx):
        medp = float(np.median(src["sparse"]["p"][pos_idx]))
        positive = min(pos_idx, key=lambda i: (abs(src["sparse"]["p"][i] - medp), int(pr.te[i])))
    else:
        positive = None
    out = {"dataset": dataset, "seed": seed, "cases": {},
           "median_material": med_count, "median_alert_p": med_p}
    for name, i in [("typical", typical), ("borderline", borderline),
                    ("typical_positive", positive)]:
        if i is None:
            continue
        rec = {"test_row": int(pr.te[i]), "y": int(pr.yte[i]),
               "p_dense": float(src["dense"]["p"][i]),
               "p_sparse": float(src["sparse"]["p"][i]),
               "m_dense": int(src["dense"]["material"][i]),
               "m_sparse": int(src["sparse"]["material"][i]),
               "res_dense": float(src["dense"]["residual"][i]),
               "res_sparse": float(src["sparse"]["residual"][i]),
               "ref_dense": float(src["dense"]["ref"]),
               "ref_sparse": float(src["sparse"]["ref"]),
               "positive_contrib": np.sort(src["sparse"]["contrib"][i])[-5:].tolist()[::-1],
               "negative_contrib": np.sort(src["sparse"]["contrib"][i])[:3].tolist()}
        out["cases"][name] = rec
    path = os.path.join(base, f"cases_seed{seed}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["yelp", "amazon"])
    ap.add_argument("seed", type=int, default=42)
    args = ap.parse_args()
    main(args.dataset, args.seed)
