# -*- coding: utf-8 -*-
"""Aggregate the five-seed score files into an equal-coverage comparison.

Reads results/scores_5seed/fis_seed*.npz (produced by
revision/scripts/run_5seed_scores.py) and prints mean±std retained AUC at
100/90/80/70/60/50% coverage for:
    envelope U(x), margin of the envelope centroid, margin of the FIS,
    margin of LR, margin of HGB.

Usage: python revision/scripts/aggregate_5seed.py
"""
import glob
import json
import os

import numpy as np

ROOT = os.getcwd()  # run from the project root
DIR = os.path.join(ROOT, "results", "scores_5seed")
COVS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]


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


def risk_coverage(y, p, unc, covs):
    order = np.argsort(np.asarray(unc, float), kind="mergesort")
    out = []
    for c in covs:
        k = max(1, int(round(c * len(y))))
        keep = order[:k]
        out.append(auc(y[keep], p[keep]))
    return out


def main():
    files = sorted(glob.glob(os.path.join(DIR, "fis_seed*.npz")))
    if not files:
        raise SystemExit("no score files; run run_5seed_scores.py first")

    rows = {"U": [], "cent_margin": [], "fis_margin": [], "lr_margin": [],
            "hgb_margin": []}
    full = {"p_fis": [], "cent": [], "p_lr": [], "p_hgb": []}

    for f in files:
        d = np.load(f)
        y = d["yte"]
        for k in full:
            full[k].append(auc(y, d[k]))
        rows["U"].append(risk_coverage(y, d["cent"], d["U"], COVS))
        rows["cent_margin"].append(
            risk_coverage(y, d["cent"], -np.abs(d["cent"] - 0.5), COVS))
        rows["fis_margin"].append(
            risk_coverage(y, d["p_fis"], -np.abs(d["p_fis"] - 0.5), COVS))
        rows["lr_margin"].append(
            risk_coverage(y, d["p_lr"], -np.abs(d["p_lr"] - 0.5), COVS))
        rows["hgb_margin"].append(
            risk_coverage(y, d["p_hgb"], -np.abs(d["p_hgb"] - 0.5), COVS))

    rows = {k: np.asarray(v, dtype=float) for k, v in rows.items()}

    print("full-coverage AUC (mean±std over seeds)")
    for k, v in full.items():
        print(f"  {k:6s} {np.mean(v):.4f} ± {np.std(v):.4f}")
    print()
    header = ["coverage"] + list(rows)
    print("  ".join(f"{h:>12}" for h in header))
    table = {}
    for i, c in enumerate(COVS):
        vals = [np.mean(rows[k][:, i]) for k in rows]
        stds = [np.std(rows[k][:, i]) for k in rows]
        print(f"{c:12.2f}" + "".join(f"  {v:.4f}±{s:.4f}" for v, s in zip(vals, stds)))
        table[str(c)] = {k: [round(float(np.mean(rows[k][:, i])), 4),
                             round(float(np.std(rows[k][:, i])), 4)]
                         for k in rows}

    out = os.path.join(DIR, "risk_coverage_5seed.json")
    json.dump({"files": [os.path.basename(f) for f in files],
               "full_auc": {k: [round(float(np.mean(v)), 4),
                                round(float(np.std(v)), 4)] for k, v in full.items()},
               "risk_coverage": table}, open(out, "w"), indent=2)
    print("saved ->", out)


if __name__ == "__main__":
    main()
