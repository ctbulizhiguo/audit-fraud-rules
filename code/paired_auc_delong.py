# -*- coding: utf-8 -*-
"""Paired AUC comparison (DeLong) and paired bootstrap CIs.

Usage:
    python revision/scripts/paired_auc_delong.py \
        --npz results/scores_main_seed42.npz --a FIS --b LR

The npz must contain a label array (default key: yte) and two score arrays
whose keys are given by --a / --b.  Scores are probabilities in [0,1].

No scipy / sklearn dependency; numpy only.
"""
import argparse

import numpy as np


# ----------------------------------------------------------------------
# DeLong
# ----------------------------------------------------------------------
def compute_midrank(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and z[j + 1] == z[i]:
            j += 1
        t[i:j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    out = np.empty(n, dtype=float)
    out[order] = t
    return out


def fast_delong(preds_sorted, m):
    """preds_sorted: (k, m+n), positives first; m = number of positives."""
    k, total = preds_sorted.shape
    n = total - m
    pos = preds_sorted[:, :m]
    neg = preds_sorted[:, m:]
    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, total))
    for r in range(k):
        tx[r, :] = compute_midrank(pos[r, :])
        ty[r, :] = compute_midrank(neg[r, :])
        tz[r, :] = compute_midrank(preds_sorted[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    cov = sx / m + sy / n
    return aucs, cov


def delong_test(y, sa, sb):
    y = np.asarray(y, dtype=int)
    order = np.argsort(-y, kind="mergesort")
    ys = y[order]
    m = int(ys.sum())
    preds = np.vstack([np.asarray(sa, float)[order], np.asarray(sb, float)[order]])
    aucs, cov = fast_delong(preds, m)
    var = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    var = max(var, 0.0)
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else np.nan
    # two-sided normal p-value
    from math import erfc, sqrt
    p = erfc(abs(z) / sqrt(2.0)) if np.isfinite(z) else np.nan
    return aucs, z, p, np.sqrt(var)


# ----------------------------------------------------------------------
# paired bootstrap
# ----------------------------------------------------------------------
def _f1_gmean(y, yhat):
    tp = np.sum((y == 1) & (yhat == 1))
    fp = np.sum((y == 0) & (yhat == 1))
    fn = np.sum((y == 1) & (yhat == 0))
    tn = np.sum((y == 0) & (yhat == 0))
    f1_pos = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f1_neg = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
    rec_pos = tp / (tp + fn) if (tp + fn) else 0.0
    rec_neg = tn / (tn + fp) if (tn + fp) else 0.0
    gm = np.sqrt(rec_pos * rec_neg)
    return 0.5 * (f1_pos + f1_neg), gm


def bootstrap_ci(y, sa, sb, metric="auc", threshold=0.5, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True),
                              rng.choice(neg, len(neg), replace=True)])
        yy = y[idx]
        if metric == "auc":
            a = _auc(yy, sa[idx])
            b = _auc(yy, sb[idx])
        else:
            ya = (sa[idx] > threshold).astype(int)
            yb = (sb[idx] > threshold).astype(int)
            a = _f1_gmean(yy, ya)[0 if metric == "f1" else 1]
            b = _f1_gmean(yy, yb)[0 if metric == "f1" else 1]
        diffs.append(a - b)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(np.mean(diffs)), float(lo), float(hi)


def _auc(y, p):
    y = np.asarray(y, dtype=int)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = compute_midrank(p)
    return (r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--a", required=True, help="key of model A scores")
    ap.add_argument("--b", required=True, help="key of model B scores")
    ap.add_argument("--y", default="yte", help="key of labels")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    d = np.load(args.npz)
    y = d[args.y].astype(int)
    sa = d[args.a].astype(float)
    sb = d[args.b].astype(float)

    aucs, z, p, se = delong_test(y, sa, sb)
    print(f"AUC {args.a} = {aucs[0]:.4f}")
    print(f"AUC {args.b} = {aucs[1]:.4f}")
    print(f"Delta = {aucs[0] - aucs[1]:+.4f}  (SE {se:.4f}, z {z:+.2f}, p {p:.4f})")
    for metric in ["auc", "f1", "gmean"]:
        m, lo, hi = bootstrap_ci(y, sa, sb, metric=metric,
                                 threshold=args.threshold, n_boot=args.boot)
        print(f"{metric:>5}: Delta {m:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()
