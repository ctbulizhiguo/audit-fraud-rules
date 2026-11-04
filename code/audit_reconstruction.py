# -*- coding: utf-8 -*-
"""Audit reconstruction and display budget.

For the FURIA-inspired learner, whose full decomposition is reconstructed for
every test case rather than only thresholded alerts, we compute how many top
contributions are needed to recover the score-margin direction and to bring
the reconstruction error below 0.1. For the FIS we
report the released display budget (Top-k absolute mass and residual), since
the per-alert contribution matrix is not part of the released artifacts.

Usage: python code/audit_reconstruction.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fuzzy_baseline as fb  # noqa: E402


def furia_curve(seed):
    X, y, deg = fb.load_yelpchi()
    Xtr, Xva, Xte, ytr, yva, yte, _, _, _ = fb.make_k16(X, y, deg, seed)
    clf = fb.FuzzyRuleLearner().fit(Xtr, ytr)
    Ms = fb._membership(Xte, clf.qs)
    n = Xte.shape[0]
    scores = np.zeros((n, 2))
    signed = []
    for r in clf.rules:
        act = np.ones(n, dtype=np.float32)
        for f, s in r["ants"]:
            act = act * Ms[f][:, s]
        c = r["conf"] * act
        scores[:, r["cls"]] += c
        signed.append(c if r["cls"] == 1 else -c)
    margin = scores[:, 1] - scores[:, 0]
    C = np.stack(signed, 1)
    order = np.argsort(-np.abs(C), 1)
    out = {"n_rules": len(clf.rules)}
    for k in [4, 8, 16]:
        idx = order[:, :k]
        part = np.take_along_axis(C, idx, 1).sum(1)
        out[str(k)] = {
            "direction_agreement": float(np.mean((part > 0) == (margin > 0))),
            "mass": float(np.mean(
                np.abs(np.take_along_axis(C, idx, 1)).sum(1)
                / (np.abs(C).sum(1) + 1e-12))),
        }
    ks = []
    for i in range(n):
        for k in range(1, min(30, C.shape[1]) + 1):
            part = C[i, order[i, :k]].sum()
            if abs(part - margin[i]) <= 0.1 and (part > 0) == (margin[i] > 0):
                ks.append(k)
                break
        else:
            ks.append(30)
    out["median_k_to_0.1"] = float(np.median(ks))
    return out


def main():
    sens = json.load(open(os.path.join(RES, "audit_sensitivity.json")))
    agg = sens["datasets"]["yelp"]["aggregate_mean_std_over_five_seed_medians"]
    released = json.load(open(os.path.join(RES, "audit_sparse_yelp.json")))["table"]
    fis = {}
    for name in ["dense", "sparse"]:
        block = agg[name]
        fis[name] = {
            "topk_mass": {str(k): block["topk_mass_median"][str(k)][0]
                          for k in [4, 8, 16]},
            "residual_median": released[name]["test_alert"]["residual_median"][0],
        }
    out = {
        "protocol": "FURIA-inspired: full decomposition over every test case, "
                    "five seeds, score-margin direction without alert thresholding; "
                    "FIS: released display budget (per-alert matrix not released)",
        "furia": {str(s): furia_curve(s) for s in fb.SEEDS},
        "fis": fis,
    }
    with open(os.path.join(RES, "audit_reconstruction.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
