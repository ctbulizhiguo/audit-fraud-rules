# -*- coding: utf-8 -*-
"""FURIA-inspired fuzzy rule baseline on FraudAmazon (k16).

Reuses the learner and the exact stratified splits from
``fuzzy_baseline.py``; only the dataset loader and the graph names differ.
The splits, k16 selection, and test labels are asserted against the
released Amazon artifacts.

Usage:
    python code/fuzzy_baseline_amazon.py 42
    python code/fuzzy_baseline_amazon.py merge
"""
import json
import os
import sys

import numpy as np

import fuzzy_baseline as fb

ROOT = fb.ROOT
RES = fb.RES
SEEDS = fb.SEEDS
GRAPHS = ["net_upu", "net_usu", "net_uvu"]


def load_amazon():
    sio = fb._scipy_io()
    m = sio.loadmat(os.path.join(ROOT, "data", "Amazon.mat"))
    X = m["features"].toarray().astype(np.float64)
    y = m["label"].ravel().astype(int)
    rels = {r: m[r].tocsr() for r in GRAPHS}
    deg = {}
    for name, A in rels.items():
        d = np.asarray(A.sum(axis=1)).ravel()
        deg[name] = (np.log1p(d),
                     np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0.0), A)
    return X, y, deg


def build_xg(X, deg, top8, top4):
    feats = []
    for name in GRAPHS:
        logdeg, invdeg, A = deg[name]
        feats.append(logdeg)
        nb = A.dot(X[:, top4]) * invdeg[:, None]
        feats.extend([nb[:, j] for j in range(4)])
    return np.column_stack([X[:, top8]] + feats)


def make_k16(X, y, deg, seed, keep_override=None):
    trv, te = fb.stratified_split(y, 0.4, seed)
    trp, vap = fb.stratified_split(y[trv], 1 / 3, seed)
    tr, va = trv[trp], trv[vap]
    cor0 = np.array([abs(fb._corr(X[tr, f], y[tr])) for f in range(X.shape[1])])
    top8 = np.argsort(-cor0)[:8]
    top4 = np.argsort(-cor0)[:4]
    XG = build_xg(X, deg, top8, top4)
    cg = np.array([abs(fb._corr(XG[tr, f], y[tr])) for f in range(XG.shape[1])])
    keep = np.argsort(-cg)[:16] if keep_override is None else np.asarray(keep_override)
    return (XG[tr][:, keep], XG[va][:, keep], XG[te][:, keep],
            y[tr], y[va], y[te], top8, top4, keep)


def run_seed(seed):
    X, y, deg = load_amazon()
    ref = json.load(open(os.path.join(RES, f"amazon_seed{seed}.json")))
    Xtr, Xva, Xte, ytr, yva, yte, top8, top4, keep = make_k16(
        X, y, deg, seed, keep_override=ref["keep"])
    assert np.array_equal(top8, ref["top8"]), "top8 mismatch"
    assert np.array_equal(keep, ref["keep"]), "k16 mismatch"
    scores = np.load(os.path.join(RES, "scores_5seed",
                                  f"amazon_fis_seed{seed}.npz"))
    assert np.array_equal(yte, scores["yte"]), "test split mismatch"

    clf = fb.FuzzyRuleLearner().fit(Xtr, ytr)
    pv = clf.predict_proba(Xva)[:, 1]
    pt = clf.predict_proba(Xte)[:, 1]
    thr = fb._best_threshold(yva, pv)
    out = {
        "seed": seed,
        "n_rules": len(clf.rules),
        "mean_antecedents": float(np.mean([len(r["ants"]) for r in clf.rules])),
        "threshold": thr,
        "val": fb._metrics(yva, pv, thr),
        "test": fb._metrics(yte, pt, thr),
    }
    with open(os.path.join(RES, f"fuzzy_amazon_seed{seed}.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def merge():
    rows = [json.load(open(os.path.join(RES, f"fuzzy_amazon_seed{s}.json")))
            for s in SEEDS]
    table = {}
    for split in ["val", "test"]:
        arr = np.array([r[split] for r in rows], dtype=float)
        table[split] = {"mean": arr.mean(0).round(6).tolist(),
                        "std": arr.std(0, ddof=1).round(6).tolist()}
    out = {"protocol": "FURIA-inspired fuzzy rule learner on Amazon k16; "
                        "5 fuzzy sets, <=5 antecedents, <=50 rules/class",
           "seeds": SEEDS,
           "n_rules": [r["n_rules"] for r in rows],
           "mean_antecedents": [round(r["mean_antecedents"], 3) for r in rows],
           "table": table}
    with open(os.path.join(RES, "fuzzy_amazon.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge()
    else:
        seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
        print(json.dumps(run_seed(seed), indent=1))
