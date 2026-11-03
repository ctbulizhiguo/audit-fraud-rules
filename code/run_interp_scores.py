# -*- coding: utf-8 -*-
"""Per-sample test scores for the interpretable-by-design baselines.

Fits DT, GAM, EBM0 and EBM on the same k16 split as the main experiment
and saves test probabilities so that equal-coverage and DeLong analyses
can include them.

Outputs: results/scores_5seed/interp_seed{seed}.npz
    yte, p_dt, p_gam, p_ebm0, p_ebm (if interpret is available)

Usage (from the project root):
    python revision/scripts/run_interp_scores.py
"""
import os
import sys
import time

import numpy as np

ROOT = os.getcwd()
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import scipy.io as sio
import scipy.sparse as sp
from scipy.stats import pointbiserialr

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer
from sklearn.tree import DecisionTreeClassifier

try:
    from interpret.glassbox import ExplainableBoostingClassifier
    HAS_EBM = True
except Exception as e:  # interpret-core not installed / import error
    print("EBM unavailable:", e)
    HAS_EBM = False

SEEDS = [42, 7, 123, 2024, 555]
OUT = os.path.join(ROOT, "results", "scores_5seed")
os.makedirs(OUT, exist_ok=True)

m = sio.loadmat("data/YelpChi.mat")
X = m["features"].toarray().astype(np.float64)
y = m["label"].ravel().astype(int)
rels = {r: m[r].tocsr() for r in ["net_rur", "net_rtr", "net_rsr"]}

DEG = {}
for name, A in rels.items():
    deg = np.asarray(A.sum(axis=1)).ravel()
    DEG[name] = (np.log1p(deg), sp.diags(1.0 / np.where(deg > 0, deg, 1.0)), A)


def build_XG(top8, top4):
    feats = []
    for name in ["net_rur", "net_rtr", "net_rsr"]:
        logdeg, Dinv, A = DEG[name]
        feats.append(logdeg)
        NB = Dinv @ A @ X[:, top4]
        feats.extend([NB[:, j] for j in range(4)])
    return np.column_stack([X[:, top8]] + feats)


def run_seed(seed):
    t0 = time.time()
    idx = np.arange(len(y))
    trv, te = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=1 / 3, stratify=y[trv], random_state=seed)
    ytr, yva, yte = y[tr], y[va], y[te]

    cor0 = np.array([abs(pointbiserialr(ytr, X[tr, f])[0]) for f in range(X.shape[1])])
    top8 = np.argsort(-cor0)[:8]
    top4 = np.argsort(-cor0)[:4]
    XG = build_XG(top8, top4)
    cg = np.array([abs(pointbiserialr(ytr, XG[tr, f])[0]) for f in range(XG.shape[1])])
    keep = np.argsort(-cg)[:16]
    Xtr, Xva, Xte = XG[tr][:, keep], XG[va][:, keep], XG[te][:, keep]

    # DT: depth tuned on validation (same grid as interp_baselines.py)
    best = None
    for depth in [3, 4, 5, 6]:
        dt = DecisionTreeClassifier(max_depth=depth, class_weight="balanced",
                                    random_state=seed).fit(Xtr, ytr)
        av = roc_auc_score(yva, dt.predict_proba(Xva)[:, 1])
        if best is None or av > best[0]:
            best = (av, depth, dt)
    p_dt = best[2].predict_proba(Xte)[:, 1]

    # GAM
    gam = make_pipeline(SplineTransformer(n_knots=10, degree=3),
                        LogisticRegression(class_weight="balanced", max_iter=3000))
    gam.fit(Xtr, ytr)
    p_gam = gam.predict_proba(Xte)[:, 1]

    out = {"yte": yte, "p_dt": p_dt, "p_gam": p_gam, "dt_depth": best[1]}
    if HAS_EBM:
        ebm0 = ExplainableBoostingClassifier(interactions=0, random_state=seed)
        ebm0.fit(Xtr, ytr)
        out["p_ebm0"] = ebm0.predict_proba(Xte)[:, 1]

        ebm = ExplainableBoostingClassifier(random_state=seed)
        ebm.fit(Xtr, ytr)
        out["p_ebm"] = ebm.predict_proba(Xte)[:, 1]

    np.savez(os.path.join(OUT, f"interp_seed{seed}.npz"), **out)
    msg = (f"seed {seed}: DT {roc_auc_score(yte, p_dt):.4f}  "
           f"GAM {roc_auc_score(yte, p_gam):.4f}")
    if HAS_EBM:
        msg += (f"  EBM0 {roc_auc_score(yte, out['p_ebm0']):.4f}"
                f"  EBM {roc_auc_score(yte, out['p_ebm']):.4f}")
    print(msg + f"  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    for s in SEEDS:
        run_seed(s)
    print("saved ->", OUT)
