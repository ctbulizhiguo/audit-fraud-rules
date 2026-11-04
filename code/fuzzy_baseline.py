# -*- coding: utf-8 -*-
"""FURIA-inspired fuzzy rule baseline on the manuscript's k16 input.

This is a compact re-implementation of the rule-induction ideas behind
FURIA (Huehn & Huellermeier, 2009): fuzzy antecedents, greedy rule
growing with a FOIL-style gain, antecedent pruning, and a confidence-
weighted vote.  We omit the IMSCI antecedent refinement of the original
implementation; the simplifications are stated in the manuscript.

The splits and the k16 feature selection reproduce the released
experiment exactly (asserted against results/scores_5seed/fis_seed*.npz).

Usage:
    python code/fuzzy_baseline.py 42
    python code/fuzzy_baseline.py merge
"""
import csv
import json
import math
import os
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
SEEDS = [42, 7, 123, 2024, 555]


def _scipy_io():
    """Import scipy.io, working around a broken PROPACK binary if needed."""
    try:
        import scipy.io as sio
        return sio
    except Exception:
        pass
    # Some local scipy builds have an incompatible _spropack object file.
    # scipy.io only needs the sparse container types, so stub the SVD kernels.
    def _stub(*args, **kwargs):
        raise RuntimeError("PROPACK stub: not available")
    for name, fns in [
        ("_spropack", ["slansvd", "slansvd_irl"]),
        ("_dpropack", ["dlansvd", "dlansvd_irl"]),
        ("_cpropack", ["clansvd", "clansvd_irl"]),
        ("_zpropack", ["zlansvd", "zlansvd_irl"]),
    ]:
        mod = types.ModuleType(f"scipy.sparse.linalg._propack.{name}")
        for fn in fns:
            setattr(mod, fn, _stub)
        sys.modules[f"scipy.sparse.linalg._propack.{name}"] = mod
    import scipy.io as sio
    return sio


# ----------------------------------------------------------------------
# Exact reproduction of the paper's 40/20/40 stratified splits
# ----------------------------------------------------------------------
def _approximate_mode(counts, n_draws, rng):
    continuous = counts / counts.sum() * n_draws
    floored = np.floor(continuous)
    need = int(n_draws - floored.sum())
    if need > 0:
        rem = continuous - floored
        for value in np.sort(np.unique(rem))[::-1]:
            inds, = np.where(rem == value)
            add = min(len(inds), need)
            inds = rng.choice(inds, size=add, replace=False)
            floored[inds] += 1
            need -= add
            if need == 0:
                break
    return floored.astype(int)


def stratified_split(y, test_size, seed):
    n = len(y)
    n_test = int(math.ceil(test_size * n))
    n_train = n - n_test
    classes, y_idx = np.unique(y, return_inverse=True)
    counts = np.bincount(y_idx)
    class_idx = np.split(np.argsort(y_idx, kind="mergesort"),
                         np.cumsum(counts)[:-1])
    rng = np.random.RandomState(seed)
    n_i = _approximate_mode(counts, n_train, rng)
    t_i = _approximate_mode(counts - n_i, n_test, rng)
    train, test = [], []
    for i in range(len(classes)):
        perm = rng.permutation(counts[i])
        perm_idx = class_idx[i].take(perm, mode="clip")
        train.extend(perm_idx[: n_i[i]])
        test.extend(perm_idx[n_i[i]: n_i[i] + t_i[i]])
    return rng.permutation(train), rng.permutation(test)


def _corr(a, b):
    a = np.asarray(a, float)
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return (a * b).sum() / den if den > 0 else 0.0


def load_yelpchi():
    sio = _scipy_io()
    m = sio.loadmat(os.path.join(ROOT, "data", "YelpChi.mat"))
    X = m["features"].toarray().astype(np.float64)
    y = m["label"].ravel().astype(int)
    rels = {r: m[r].tocsr() for r in ["net_rur", "net_rtr", "net_rsr"]}
    deg = {}
    for name, A in rels.items():
        d = np.asarray(A.sum(axis=1)).ravel()
        deg[name] = (np.log1p(d),
                     np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0.0), A)
    return X, y, deg


def build_xg(X, deg, top8, top4):
    feats = []
    for name in ["net_rur", "net_rtr", "net_rsr"]:
        logdeg, invdeg, A = deg[name]
        feats.append(logdeg)
        nb = A.dot(X[:, top4]) * invdeg[:, None]
        feats.extend([nb[:, j] for j in range(4)])
    return np.column_stack([X[:, top8]] + feats)


def make_k16(X, y, deg, seed):
    trv, te = stratified_split(y, 0.4, seed)
    trp, vap = stratified_split(y[trv], 1 / 3, seed)
    tr, va = trv[trp], trv[vap]
    cor0 = np.array([abs(_corr(X[tr, f], y[tr])) for f in range(X.shape[1])])
    top8 = np.argsort(-cor0)[:8]
    top4 = np.argsort(-cor0)[:4]
    XG = build_xg(X, deg, top8, top4)
    cg = np.array([abs(_corr(XG[tr, f], y[tr])) for f in range(XG.shape[1])])
    keep = np.argsort(-cg)[:16]
    return (XG[tr][:, keep], XG[va][:, keep], XG[te][:, keep],
            y[tr], y[va], y[te], top8, top4, keep)


# ----------------------------------------------------------------------
# FURIA-inspired fuzzy rule learner
# ----------------------------------------------------------------------
def _fit_quantiles(X, n_sets):
    qs = []
    for f in range(X.shape[1]):
        q = np.quantile(X[:, f], np.linspace(0, 1, n_sets))
        q = np.maximum.accumulate(q)
        for k in range(1, len(q)):
            if q[k] <= q[k - 1]:
                q[k] = q[k - 1] + 1e-9
        qs.append(q)
    return qs


def _membership(X, qs):
    out = []
    n_sets = len(qs[0])
    for f in range(X.shape[1]):
        q = qs[f]
        width = max((q[-1] - q[0]) / max(n_sets - 1, 1), 1e-9)
        M = np.zeros((X.shape[0], n_sets), dtype=np.float32)
        for k in range(n_sets):
            M[:, k] = np.maximum(0.0, 1.0 - np.abs(X[:, f] - q[k]) / width)
        out.append(M)
    return out


class FuzzyRuleLearner:
    def __init__(self, n_sets=5, max_ant=5, max_rules=50, min_conf=0.0):
        self.n_sets = n_sets
        self.max_ant = max_ant
        self.max_rules = max_rules
        self.min_conf = min_conf

    def fit(self, X, y):
        self.qs = _fit_quantiles(X, self.n_sets)
        Ms = _membership(X, self.qs)
        rules = []
        for cls in (0, 1):
            pos = y == cls
            neg = ~pos
            remaining = pos.copy()
            n_neg = int(neg.sum())
            count = 0
            while remaining.sum() > 0 and count < self.max_rules:
                w = np.ones(len(y), dtype=np.float32)
                ants, used = [], set()
                for _ in range(self.max_ant):
                    best = None
                    P = float(remaining.sum())
                    for f in range(X.shape[1]):
                        if f in used:
                            continue
                        A = w[:, None] * Ms[f]
                        p = A[remaining].sum(0)
                        n = A[neg].sum(0)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            gains = p * (np.log2((p + 1e-12) / (p + n + 1e-12))
                                         - math.log2(P / (P + n_neg)))
                        s = int(np.argmax(gains))
                        if not np.isfinite(gains[s]):
                            continue
                        if best is None or gains[s] > best[0]:
                            best = (float(gains[s]), f, s, A[:, s])
                    if best is None or best[0] <= 1e-9:
                        break
                    _, f, s, w = best
                    ants.append((f, s))
                    used.add(f)
                    if w[neg].sum() < 0.5:
                        break
                if not ants:
                    break

                def conf_of(aa):
                    ww = np.ones(len(y), dtype=np.float32)
                    for f, s in aa:
                        ww = ww * Ms[f][:, s]
                    return float(ww[remaining].sum()
                                 / (ww[remaining].sum() + ww[neg].sum() + 1e-12))

                changed = True
                while changed and len(ants) > 1:
                    changed = False
                    base = conf_of(ants)
                    for i in range(len(ants)):
                        aa = ants[:i] + ants[i + 1:]
                        if conf_of(aa) >= base - 1e-6:
                            ants = aa
                            changed = True
                            break
                ww = np.ones(len(y), dtype=np.float32)
                for f, s in ants:
                    ww = ww * Ms[f][:, s]
                conf = conf_of(ants)
                cov = float(ww[remaining].sum() / max(remaining.sum(), 1))
                if conf >= self.min_conf and cov > 0:
                    rules.append({"cls": cls, "ants": list(ants),
                                  "conf": conf, "cov": cov})
                remaining &= ~(ww > 0.5)
                count += 1
        self.rules = rules
        return self

    def predict_proba(self, X):
        Ms = _membership(X, self.qs)
        scores = np.zeros((X.shape[0], 2), dtype=np.float64)
        for r in self.rules:
            act = np.ones(X.shape[0], dtype=np.float32)
            for f, s in r["ants"]:
                act = act * Ms[f][:, s]
            scores[:, r["cls"]] += r["conf"] * act
        den = scores.sum(1, keepdims=True)
        den[den == 0] = 1
        return scores / den


def _auc(y, p):
    order = np.argsort(p)
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _metrics(y, p, thr=0.5):
    pred = (p > thr).astype(int)
    f1s, rec = [], []
    for c in (0, 1):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec_c = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec_c / (prec + rec_c) if prec + rec_c else 0.0)
        rec.append(rec_c)
    return (_auc(y, p), float(np.mean(f1s)), float(math.sqrt(rec[0] * rec[1])))


def _best_threshold(y, p):
    """Validation-only threshold that maximizes G-mean (tie-break F1)."""
    best = (-1.0, -1.0, 0.5)
    for thr in np.linspace(0.01, 0.99, 99):
        auc, f1, gm = _metrics(y, p, thr)
        if gm > best[0] + 1e-12 or (abs(gm - best[0]) <= 1e-12 and f1 > best[1]):
            best = (gm, f1, float(thr))
    return best[2]


def run_seed(seed):
    X, y, deg = load_yelpchi()
    Xtr, Xva, Xte, ytr, yva, yte, top8, top4, keep = make_k16(X, y, deg, seed)
    ref = np.load(os.path.join(RES, "scores_5seed", f"fis_seed{seed}.npz"))
    assert np.array_equal(yte, ref["yte"]), "test split mismatch"
    assert np.array_equal(top8, ref["top8"]), "top8 mismatch"
    assert np.array_equal(top4, ref["top4"]), "top4 mismatch"
    assert np.array_equal(keep, ref["keep"]), "k16 mismatch"

    clf = FuzzyRuleLearner().fit(Xtr, ytr)
    pv = clf.predict_proba(Xva)[:, 1]
    pt = clf.predict_proba(Xte)[:, 1]
    thr = _best_threshold(yva, pv)
    out = {
        "seed": seed,
        "n_rules": len(clf.rules),
        "mean_antecedents": float(np.mean([len(r["ants"]) for r in clf.rules])),
        "threshold": thr,
        "val": _metrics(yva, pv, thr),
        "test": _metrics(yte, pt, thr),
    }
    with open(os.path.join(RES, f"fuzzy_seed{seed}.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def merge():
    rows = [json.load(open(os.path.join(RES, f"fuzzy_seed{s}.json")))
            for s in SEEDS]
    table = {}
    for split in ["val", "test"]:
        arr = np.array([r[split] for r in rows], dtype=float)
        table[split] = {"mean": arr.mean(0).round(6).tolist(),
                        "std": arr.std(0, ddof=1).round(6).tolist()}
    out = {"protocol": "FURIA-inspired fuzzy rule learner on k16; "
                        "5 fuzzy sets, <=5 antecedents, <=50 rules/class",
           "seeds": SEEDS,
           "n_rules": [r["n_rules"] for r in rows],
           "mean_antecedents": [round(r["mean_antecedents"], 3) for r in rows],
           "table": table}
    with open(os.path.join(RES, "fuzzy_baseline.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge()
    else:
        seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
        print(json.dumps(run_seed(seed), indent=1))
