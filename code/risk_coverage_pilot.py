# -*- coding: utf-8 -*-
"""Pilot risk-coverage comparison: ensemble envelope U vs margin |p-0.5|.

Uses the arrays saved by the original IT2 run (seed 42):
    results/it2_plot_arrays.npz  ->  U, cent, yte

No scipy / sklearn dependency; numpy only.

Usage:
    python revision/scripts/risk_coverage_pilot.py
"""
import argparse
import os

import numpy as np


def rankdata(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    ranks = np.empty(len(a), dtype=float)
    i = 0
    n = len(a)
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def auc(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(p)
    return (r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def risk_coverage(y, p, uncertainty, coverages):
    """Retained-set AUC after abstaining on the highest `uncertainty`."""
    out = []
    n = len(y)
    order = np.argsort(np.asarray(uncertainty, dtype=float), kind="mergesort")
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        keep = order[:k]
        out.append(auc(y[keep], p[keep]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="results/it2_plot_arrays.npz")
    ap.add_argument("--out", default="revision/risk_coverage_pilot.csv")
    args = ap.parse_args()

    if not os.path.exists(args.npz):
        raise SystemExit(f"missing {args.npz}; run from the project root")

    d = np.load(args.npz)
    y = d["yte"].astype(int) if "yte" in d.files else d["yt"].astype(int)
    p = d["cent"] if "cent" in d.files else d["p_c"]
    U = d["U"]

    margin = np.abs(p - 0.5)
    # entropy is a monotone transform of margin for binary p; included only
    # to show that it induces the same abstention ranking.
    eps = 1e-12
    pc = np.clip(p, eps, 1 - eps)
    entropy = -(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))

    coverages = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    rows = []
    rows.append(["coverage", "U", "margin", "entropy", "random"])
    rng = np.random.default_rng(0)
    rand_score = rng.random(len(y))

    auc_u = risk_coverage(y, p, U, coverages)
    auc_m = risk_coverage(y, p, -margin, coverages)
    auc_e = risk_coverage(y, p, entropy, coverages)
    auc_r = risk_coverage(y, p, rand_score, coverages)

    print(f"n={len(y)}  positives={int(y.sum())}  full AUC={auc(y, p):.4f}  "
          f"mean U={U.mean():.4f}")
    print(f"corr(U, margin)={np.corrcoef(U, margin)[0, 1]:.3f}  "
          f"corr(U, entropy)={np.corrcoef(U, entropy)[0, 1]:.3f}")
    print()
    print(f"{'coverage':>8} {'U':>8} {'margin':>8} {'entropy':>8} {'random':>8}")
    for i, cov in enumerate(coverages):
        print(f"{cov:8.2f} {auc_u[i]:8.4f} {auc_m[i]:8.4f} "
              f"{auc_e[i]:8.4f} {auc_r[i]:8.4f}")
        rows.append([cov, auc_u[i], auc_m[i], auc_e[i], auc_r[i]])

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
