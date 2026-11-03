# -*- coding: utf-8 -*-
"""Re-run the YelpChi FIS + ensemble envelope for five seeds and save
per-sample test scores, so that equal-coverage / DeLong analyses can be
done without retraining.

Outputs (results/scores_5seed/fis_seed{seed}.npz):
    yte, p_fis, cent, U, p_lr, p_hgb

Usage (from the project root):
    python revision/scripts/run_5seed_scores.py
"""
import os
import sys
import time

import numpy as np

ROOT = os.getcwd()  # run from the project root
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import experiment_formal2 as ef  # loads YelpChi and defines the FIS helpers

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, train_test_split

SEEDS = [42, 7, 123, 2024, 555]
OUT = os.path.join(ROOT, "results", "scores_5seed")
os.makedirs(OUT, exist_ok=True)

X = ef.X
y = ef.y


def pbc(a, b):
    """Point-biserial correlation without scipy.stats."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def run_seed(seed):
    t0 = time.time()
    idx = np.arange(len(y))
    trv, te = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=1 / 3, stratify=y[trv], random_state=seed)
    ytr, yva, yte = y[tr], y[va], y[te]

    # train-only feature selection (same protocol as experiment_formal2.py)
    cor0 = np.array([abs(pbc(ytr, X[tr, f])) for f in range(X.shape[1])])
    top8 = np.argsort(-cor0)[:8]
    top4 = np.argsort(-cor0)[:4]
    XG = ef.build_XG(top8, top4)
    cg = np.array([abs(pbc(ytr, XG[tr, f])) for f in range(XG.shape[1])])
    keep = np.argsort(-cg)[:16]

    # FIS at the protocol-selected configuration (C=1.0, R=2000)
    C, R = 1.0, 2000
    p_fis = ef.fis_fit_predict(XG[tr], ytr, XG[te], keep, C=C, R_cap=R, seed=seed)

    # ensemble envelope: primary + 5 fold replicas
    preds = [ef.fis_fit_predict(XG[tr], ytr, XG[te], keep, C=C, R_cap=R, seed=seed)]
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    for k, (tri_, _) in enumerate(kf.split(XG[tr])):
        preds.append(ef.fis_fit_predict(XG[tr][tri_], ytr[tri_], XG[te], keep,
                                        C=C, R_cap=R, seed=seed + k))
    P = np.column_stack(preds)
    cent = P.mean(axis=1)
    U = P.max(axis=1) - P.min(axis=1)

    # same-input classical baselines (for margin comparisons)
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
        XG[tr][:, keep], ytr)
    p_lr = lr.predict_proba(XG[te][:, keep])[:, 1]

    hgb = HistGradientBoostingClassifier(random_state=seed).fit(
        XG[tr][:, keep], ytr)
    p_hgb = hgb.predict_proba(XG[te][:, keep])[:, 1]

    path = os.path.join(OUT, f"fis_seed{seed}.npz")
    np.savez(path, yte=yte, p_fis=p_fis, cent=cent, U=U,
             p_lr=p_lr, p_hgb=p_hgb,
             top8=top8, top4=top4, keep=keep)
    print(f"seed {seed}: n={len(yte)}  auc_fis={_auc(yte, p_fis):.4f}  "
          f"auc_cent={_auc(yte, cent):.4f}  meanU={U.mean():.4f}  "
          f"({time.time() - t0:.0f}s)", flush=True)


def _auc(y, p):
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


if __name__ == "__main__":
    for s in SEEDS:
        run_seed(s)
    print("saved ->", OUT)
