# -*- coding: utf-8 -*-
"""Revision core for ASOC-D-26-19881.

Key modelling changes relative to the submitted code:
  * inference uses a product t-norm over Gaussian terms with effective spread
    sigma_eff = sqrt(F) * sigma (previously described as a geometric mean);
  * the same effective spread is used for rule learning/strength, so the terms
    shown are the terms used at inference;
  * rule quality is reported with hard support counts and beta-shrunk
    consequent/confidence;
  * audit burden can be computed relative to zero activation (raw) or to each
    rule's mean training activation (centered);
  * splits can be group-disjoint for YelpChi (R-U-R components).

Run scripts from the replication root.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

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
import scipy.io as sio
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.special import expit
from scipy.stats import pointbiserialr
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

SEEDS = [42, 7, 123, 2024, 555]
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(ROOT, "data")


@dataclass
class Dataset:
    name: str
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    graph_tags: Tuple[str, ...]
    graph_matrices: Tuple[sp.spmatrix, ...]
    homo: sp.spmatrix
    standardize: bool


@dataclass
class Prepared:
    dataset: str
    seed: int
    split: str
    tr: np.ndarray
    va: np.ndarray
    te: np.ndarray
    top8: np.ndarray
    top4: np.ndarray
    keep: np.ndarray
    feature_names: List[str]
    Vtr: np.ndarray
    Vva: np.ndarray
    Vte: np.ndarray
    ytr: np.ndarray
    yva: np.ndarray
    yte: np.ndarray
    split_audit: Dict


@lru_cache(maxsize=4)
def load_dataset(name: str) -> Dataset:
    if name.lower() in ("yelp", "yelpchi"):
        m = sio.loadmat(os.path.join(DATA, "YelpChi.mat"))
        X = m["features"].toarray().astype(np.float64)
        y = m["label"].ravel().astype(int)
        tags = ("RUR", "RTR", "RSR")
        mats = tuple(m[f"net_{t.lower()}"].tocsr() for t in tags)
        homo = m["homo"].tocsr()
        _, comp = connected_components(mats[0], directed=False)
        return Dataset("YelpChi", X, y, comp.astype(int), tags, mats, homo,
                       standardize=False)
    if name.lower() in ("amazon", "fraudamazon"):
        m = sio.loadmat(os.path.join(DATA, "Amazon.mat"))
        X = m["features"].toarray().astype(np.float64)
        y = m["label"].ravel().astype(int)
        tags = ("UPU", "USU", "UVU")
        mats = tuple(m[f"net_{t.lower()}"].tocsr() for t in tags)
        homo = m["homo"].tocsr()
        # each node is a user; the group id is the node itself
        return Dataset("FraudAmazon", X, y, np.arange(len(y)), tags, mats,
                       homo, standardize=True)
    raise ValueError(name)


def _split_name(disjoint: bool) -> str:
    return "user_disjoint" if disjoint else "random"


def split_indices(ds: Dataset, seed: int, disjoint: bool = False) -> Dict[str, np.ndarray]:
    """Return 40/20/40 train/val/test indices.

    For YelpChi with disjoint=True, whole R-U-R connected components (users)
    are assigned to one partition using StratifiedGroupKFold on five folds
    (folds 0,1 = test; fold 2 = validation; folds 3,4 = train).  This keeps
    review-level class prevalence stratified as closely as the group
    constraint allows.  FraudAmazon nodes are users, so the ordinary node
    split is already user-disjoint.
    """
    # Official CARE-GNN / DGL FraudDataset / GADBench convention: Amazon.mat nodes
    # 0..3304 are unlabeled placeholders (stored label value 0) and never enter splits.
    idx = np.arange(3305, len(ds.y)) if ds.name == "FraudAmazon" else np.arange(len(ds.y))
    if ds.name == "YelpChi" and disjoint:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(sgkf.split(idx, ds.y, groups=ds.groups))
        tr = np.concatenate([folds[3][1], folds[4][1]])
        va = folds[2][1]
        te = np.concatenate([folds[0][1], folds[1][1]])
    else:
        trv, te = train_test_split(idx, test_size=0.4, stratify=ds.y[idx],
                                   random_state=seed)
        tr, va = train_test_split(trv, test_size=1 / 3, stratify=ds.y[trv],
                                  random_state=seed)
    return {"tr": tr, "va": va, "te": te}


def _pbc(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _select_features(ds: Dataset, tr: np.ndarray, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    y = ds.y
    cor0 = np.array([abs(_pbc(X[tr, f], y[tr])) for f in range(X.shape[1])])
    top8 = np.argsort(-cor0)[:8]
    top4 = np.argsort(-cor0)[:4]
    # label-free degree features
    feats = []
    for A in ds.graph_matrices:
        deg = np.asarray(A.sum(axis=1)).ravel()
        logdeg = np.log1p(deg)
        inv = np.where(deg > 0, 1.0 / np.where(deg > 0, deg, 1.0), 0.0)
        nb = A.dot(X[:, top4]) * inv[:, None]
        feats.append(logdeg)
        feats.extend([nb[:, j] for j in range(4)])
    XG = np.column_stack([X[:, top8]] + feats)
    cg = np.array([abs(_pbc(XG[tr, f], y[tr])) for f in range(XG.shape[1])])
    keep = np.argsort(-cg)[:16]
    names = []
    for i, fi in enumerate(top8):
        names.append(f"raw_x{fi + 1}")
    base = 8
    for tag, A in zip(ds.graph_tags, ds.graph_matrices):
        names.append(f"deg_{tag}")
        for j, fi in enumerate(top4):
            names.append(f"{tag}_nb_x{fi + 1}")
        base += 5
    kname = [names[j] for j in keep]
    return top8, top4, keep, XG, kname


def prepare(ds: Dataset, seed: int, disjoint: bool = False) -> Prepared:
    sp = split_indices(ds, seed, disjoint)
    tr, va, te = sp["tr"], sp["va"], sp["te"]
    X = ds.X.copy()
    if ds.standardize:
        mu = X[tr].mean(axis=0)
        sd = X[tr].std(axis=0)
        sd[sd == 0] = 1.0
        X = (X - mu) / sd
    top8, top4, keep, XG, names = _select_features(ds, tr, X)
    audit = {
        "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
        "prevalence_train": round(float(ds.y[tr].mean()), 6),
        "prevalence_val": round(float(ds.y[va].mean()), 6),
        "prevalence_test": round(float(ds.y[te].mean()), 6),
    }
    if ds.name == "YelpChi":
        tr_groups = set(ds.groups[tr].tolist())
        audit["share_test_reviews_with_train_user"] = round(float(np.mean(
            [g in tr_groups for g in ds.groups[te]])), 6)
        audit["share_val_reviews_with_train_user"] = round(float(np.mean(
            [g in tr_groups for g in ds.groups[va]])), 6)
        audit["n_shared_users_train_test"] = int(
            len(set(ds.groups[te].tolist()) & tr_groups))
    return Prepared(ds.name, seed, _split_name(disjoint), tr, va, te,
                    top8, top4, keep, names,
                    XG[tr][:, keep], XG[va][:, keep], XG[te][:, keep],
                    ds.y[tr], ds.y[va], ds.y[te], audit)


def fit_mfs(V: np.ndarray, KT: int = 3, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    F = V.shape[1]
    centers = np.zeros((F, KT))
    sigmas = np.zeros((F, KT))
    for f in range(F):
        v = V[:, f].reshape(-1, 1)
        km = KMeans(n_clusters=KT, n_init=8, random_state=seed).fit(v)
        order = np.argsort(km.cluster_centers_.ravel())
        centers[f] = km.cluster_centers_.ravel()[order]
        lab = km.labels_
        gstd = max(v.std(), 1e-3)
        for k in range(KT):
            mb = v[lab == order[k]]
            sigmas[f, k] = max(mb.std() if len(mb) > 1 else 0.3 * gstd,
                               0.05 * gstd)
    return centers, sigmas


def effective_sigmas(sigmas: np.ndarray, F: int, width_multiplier: Optional[float] = None) -> np.ndarray:
    """Effective widths.  Default sqrt(F) is the current geometric-mean model
    rewritten as a product t-norm; width_multiplier=1 gives the strict product
    variant (to be used with log-domain normalization)."""
    lam = np.sqrt(F) if width_multiplier is None else float(width_multiplier)
    return sigmas * lam


@dataclass
class RuleBase:
    antes: np.ndarray
    centers: np.ndarray
    sigmas_base: np.ndarray
    sigmas_eff: np.ndarray
    n0: np.ndarray
    n1: np.ndarray
    strength: np.ndarray
    support: np.ndarray
    coverage: np.ndarray


def build_rule_base(V: np.ndarray, y: np.ndarray, centers: np.ndarray,
                    sigmas_base: np.ndarray, R_cap: int = 2000,
                    width_multiplier: Optional[float] = None) -> RuleBase:
    F = V.shape[1]
    sig_eff = effective_sigmas(sigmas_base, F, width_multiplier)
    mem = np.exp(-0.5 * ((V[:, :, None] - centers[None]) / sig_eff[None]) ** 2)
    ante = mem.argmax(axis=2)
    # strength at the effective width: product of the modal memberships
    s_all = np.take_along_axis(mem, ante[:, :, None], 2).squeeze(2).prod(axis=1)
    cells: Dict[Tuple[int, ...], List[float]] = {}
    for i in range(len(V)):
        t = tuple(ante[i].tolist())
        c = cells.setdefault(t, [0.0, 0.0, 0.0, 0.0])
        c[int(y[i])] += s_all[i]
        c[2 + int(y[i])] += 1.0
    cl = sorted(cells.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))[:R_cap]
    antes = np.array([list(t) for t, _ in cl], dtype=int)
    n0 = np.array([c[2] for _, c in cl], dtype=float)
    n1 = np.array([c[3] for _, c in cl], dtype=float)
    strength = np.array([c[0] + c[1] for _, c in cl])
    support = n0 + n1
    coverage = support / max(len(V), 1)
    return RuleBase(antes, centers, sigmas_base, sig_eff, n0, n1, strength,
                    support, coverage)


def activations(V: np.ndarray, rb: RuleBase) -> np.ndarray:
    """Product t-norm activations at the effective width."""
    n, F = V.shape
    R = rb.antes.shape[0]
    fidx = np.arange(F)
    A = np.empty((n, R), dtype=np.float64)
    for r in range(R):
        a = rb.antes[r]
        z = (V - rb.centers[fidx, a]) / rb.sigmas_eff[fidx, a]
        A[:, r] = np.exp(-0.5 * (z * z).sum(axis=1))
    return A


def soft_activations_geo(V: np.ndarray, rb: RuleBase) -> np.ndarray:
    """Equivalent geometric-mean form, useful as a numerical cross-check."""
    n, F = V.shape
    R = rb.antes.shape[0]
    fidx = np.arange(F)
    A = np.empty((n, R), dtype=np.float64)
    for r in range(R):
        a = rb.antes[r]
        z = (V - rb.centers[fidx, a]) / rb.sigmas_base[fidx, a]
        A[:, r] = np.exp(-0.5 * (z * z).mean(axis=1))
    return A


def fit_dense_head(A: np.ndarray, y: np.ndarray, C: float = 1.0,
                   seed: int = 42) -> LogisticRegression:
    clf = LogisticRegression(class_weight="balanced", max_iter=3000,
                             C=C, random_state=seed)
    clf.fit(A, y)
    return clf


def _coverage_weights(coverage: np.ndarray, gamma: float) -> np.ndarray:
    med = float(np.median(coverage))
    return (np.maximum(coverage, 0.1 * med) / med) ** (-gamma)


def fit_sparse_head(Atr: np.ndarray, ytr: np.ndarray, coverage: np.ndarray,
                    C: float, gamma: float, seed: int = 42):
    rho = _coverage_weights(coverage, gamma)
    Z = Atr / rho
    clf = LogisticRegression(penalty="l1", solver="liblinear",
                             class_weight="balanced", max_iter=3000, C=C,
                             intercept_scaling=100, random_state=seed)
    # Capture ConvergenceWarning explicitly instead of suppressing it globally.
    # liblinear signals non-convergence via warning (not exception) and still
    # returns finite weights; record n_iter and warning status for audit.
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(Z, ytr)
    cws = [str(w.message) for w in ws if issubclass(w.category, ConvergenceWarning)]
    fit_sparse_head.last_info = {
        "n_iter": int(clf.n_iter_[0]),
        "max_iter": int(clf.max_iter),
        "convergence_warnings": cws,
        "converged": bool(len(cws) == 0 and int(clf.n_iter_[0]) < int(clf.max_iter)),
    }
    w = clf.coef_[0] / rho
    w0 = float(clf.intercept_[0])
    return w, w0


def predict(A: np.ndarray, w: np.ndarray, w0: float) -> np.ndarray:
    return expit(w0 + A @ w)


def gmean_at(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> float:
    pred = (p > thr).astype(int)
    return float(np.sqrt(recall_score(y, pred, pos_label=1, zero_division=0)
                         * recall_score(y, pred, pos_label=0, zero_division=0)))


def metrics_basic(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> Dict[str, float]:
    pred = (p > thr).astype(int)
    return {
        "AUC": float(roc_auc_score(y, p)),
        "AP": float(average_precision_score(y, p)),
        "F1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "G_mean": float(gmean_at(y, p, thr)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "n_alerts": int(pred.sum()),
        "alert_share": float(pred.mean()),
    }


def ranking_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    order = np.argsort(-p, kind="mergesort")
    out = {"AUC": float(roc_auc_score(y, p)),
           "AP": float(average_precision_score(y, p))}
    for frac in (0.01, 0.05):
        k = int(np.ceil(frac * len(y)))
        out[f"precision_top_{int(frac * 100)}pct"] = float(y[order[:k]].mean())
    return out


def alpha_shrunk_stats(n0: np.ndarray, n1: np.ndarray, base_rate: float,
                       alpha: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = n0 + n1
    raw_c = np.divide(n1, n, out=np.full_like(n, base_rate, dtype=float),
                      where=n > 0)
    raw_kappa = np.divide(np.abs(n1 - n0), n, out=np.zeros_like(n),
                          where=n > 0)
    shrunk_c = (n1 + alpha * base_rate) / (n + alpha)
    # confidence implied by the Beta-shrunk posterior consequent
    shrunk_kappa = np.abs(2 * shrunk_c - 1)
    return shrunk_c, shrunk_kappa, raw_c


def _relative_components(Aal: np.ndarray, w: np.ndarray, w0: float,
                         baseline_A: np.ndarray):
    contrib = (Aal - baseline_A[None, :]) * w
    ref = w0 + float(np.dot(baseline_A, w))
    return contrib, ref


def audit_block(A: np.ndarray, w: np.ndarray, w0: float, y: np.ndarray,
                prob: np.ndarray, tau: float = 0.01,
                train_mean_A: Optional[np.ndarray] = None,
                typical_A: Optional[np.ndarray] = None) -> Dict:
    """Burden/audit metrics conditional on alerts (prob > 0.5).

    The primary reference will be ``typical_A`` (activation at a reachable
    typical input, e.g. the training median profile).  ``train_mean_A`` is
    retained as the mean-activation sensitivity requested by Reviewer 1.
    """
    alert = prob > 0.5
    n_alerts = int(alert.sum())
    if n_alerts == 0:
        return {"n_alerts": 0, "material_median": 0.0, "material_q25": 0.0,
                "material_q75": 0.0, "top8_mass_median": 0.0,
                "residual_median": 0.0, "material_median_centered": 0.0,
                "top8_mass_median_centered": 0.0,
                "residual_median_centered": 0.0}
    Aal = A[alert]
    out = {"n_alerts": n_alerts}
    components = {"raw": (Aal * w, w0)}
    if train_mean_A is not None:
        components["mean_centered"] = _relative_components(
            Aal, w, w0, train_mean_A)
    if typical_A is not None:
        components["typical_centered"] = _relative_components(
            Aal, w, w0, typical_A)
    for name, (contrib, ref) in components.items():
        out[name] = _burden(contrib, ref, tau)
    flat_prefix = {"raw": "", "mean_centered": "_centered",
                   "typical_centered": "_typical"}
    for name, (contrib, ref) in components.items():
        for k in ("material_median", "material_q25", "material_q75",
                  "top8_mass_median", "residual_median"):
            out[k + flat_prefix[name]] = out[name][k]
    return out


def _burden(contrib: np.ndarray, ref: float, tau: float) -> Dict[str, float]:
    abs_c = np.abs(contrib)
    material = (abs_c > tau).sum(axis=1)
    # display convention of the manuscript: five strongest positive and three
    # strongest negative contributions; residual after reference + display
    pos5 = np.partition(contrib, -5, axis=1)[:, -5:]
    neg3 = np.partition(contrib, 2, axis=1)[:, :3]
    shown = np.where(pos5 > 1e-3, pos5, 0.0).sum(axis=1)
    shown += np.where(neg3 < -1e-3, neg3, 0.0).sum(axis=1)
    logit = ref + contrib.sum(axis=1)
    top8 = np.partition(abs_c, -8, axis=1)[:, -8:].sum(axis=1)
    denom = np.maximum(abs_c.sum(axis=1), 1e-12)
    return {
        "material_median": float(np.median(material)),
        "material_q25": float(np.percentile(material, 25)),
        "material_q75": float(np.percentile(material, 75)),
        "top8_mass_median": float(np.median(top8 / denom)),
        "residual_median": float(np.median(np.abs(logit - ref - shown))),
    }


def direction_recovery(A: np.ndarray, w: np.ndarray, w0: float,
                       train_mean_A: Optional[np.ndarray] = None,
                       baseline_A: Optional[np.ndarray] = None,
                       ks: Sequence[int] = (4, 8, 16, 32, 64, 128)) -> Dict:
    """How many top absolute contributions recover the logit direction.

    ``baseline_A`` is the reference activation vector (e.g. typical profile);
    ``train_mean_A`` is accepted for backward compatibility, but baseline_A
    takes precedence.  The reference (intercept or centered baseline) is
    always included.  At k equal to the number of rules the reconstruction is
    exact.
    """
    if baseline_A is None and train_mean_A is not None:
        baseline_A = train_mean_A
    if baseline_A is None:
        contrib = A * w
        ref = w0
    else:
        contrib, ref = _relative_components(A, w, w0, baseline_A)
    logit = w0 + A @ w
    order = np.argsort(-np.abs(contrib), axis=1)
    out = {"n": int(A.shape[0])}
    for k in ks:
        kk = min(k, contrib.shape[1])
        top = np.take_along_axis(contrib, order[:, :kk], 1)
        part = ref + top.sum(axis=1)
        out[str(k)] = {
            "direction": float(np.mean((part > 0) == (logit > 0))),
            "mass": float(np.mean(np.abs(top).sum(axis=1)
                                   / np.maximum(np.abs(contrib).sum(axis=1), 1e-12))),
        }
    maxk = min(200, contrib.shape[1])
    kk = []
    for i in range(A.shape[0]):
        found = maxk
        for k in range(1, maxk + 1):
            part = ref + contrib[i, order[i, :k]].sum()
            if abs(part - logit[i]) <= 0.1 and (part > 0) == (logit[i] > 0):
                found = k
                break
        kk.append(found)
    out["median_k_to_0.1"] = float(np.median(kk))
    return out
