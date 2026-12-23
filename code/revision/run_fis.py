# -*- coding: utf-8 -*-
"""Fit the revised (effective-width, support-semantics) FIS per seed.

Usage (from replication root):
    python code/revision/run_fis.py yelp 42 random
    python code/revision/run_fis.py yelp 42 user_disjoint
    python code/revision/run_fis.py amazon 42 random

Outputs:
    results/revision/<dataset>/<split>/seed<seed>.json
    results/revision/<dataset>/<split>/seed<seed>.npz
The dense head is validation-selected over C in {0.1,0.3,1.0} and
R in {1000,2000}; the sparse head uses the same protocol grid as the
submission, but with support coverage and effective-width rule learning.
"""
import argparse
import json
import os
import sys
import time
import warnings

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

# Do not suppress warnings globally: ConvergenceWarning is recorded per candidate below.

DENSE_C = [0.1, 0.3, 1.0]
DENSE_R = [1000, 2000]
SPARSE_C = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
SPARSE_GAMMA = [0.0, 0.5, 1.0]


def _safe(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _candidate_metrics(y, p, A, w, w0, tau=0.01, typical_A=None):
    m = core.metrics_basic(y, p)
    b = core.audit_block(A, w, w0, y, p, tau=tau, typical_A=typical_A)
    m.update({
        "material_median_raw": b["material_median"],
        "material_median_typical": b.get("material_median_typical", b["material_median"]),
        "n_effective": int(np.sum(np.abs(w) > 0.01)),
        "n_nonzero": int(np.sum(w != 0)),
    })
    return m


def main(dataset, seed, split):
    t0 = time.time()
    ds = core.load_dataset(dataset)
    disjoint = split == "user_disjoint"
    pr = core.prepare(ds, seed, disjoint=disjoint)
    centers, sigmas = core.fit_mfs(pr.Vtr, seed=seed)
    rb = core.build_rule_base(pr.Vtr, pr.ytr, centers, sigmas, R_cap=2000)
    Atr = core.activations(pr.Vtr, rb)
    Ava = core.activations(pr.Vva, rb)
    Ate = core.activations(pr.Vte, rb)
    # Reachable typical-profile reference: coordinate-wise median of the
    # training split.  This is the primary audit reference selected in the
    # revision; mean training activation is retained as a sensitivity.
    typical_x = np.median(pr.Vtr, axis=0)
    typical_A_full = core.activations(typical_x.reshape(1, -1), rb)[0]

    # ----- dense head selection by validation AUC -----
    dense_candidates = []
    selected_dense = None
    for R in DENSE_R:
        for C in DENSE_C:
            clf = core.fit_dense_head(Atr[:, :R], pr.ytr, C=C, seed=seed)
            pva = core.predict(Ava[:, :R], clf.coef_[0], float(clf.intercept_[0]))
            v = core.metrics_basic(pr.yva, pva)
            rec = {"C": C, "R_cap": R, "val": {k: v[k] for k in
                   ("AUC", "AP", "F1_macro", "G_mean")}}
            dense_candidates.append(rec)
            if selected_dense is None or v["AUC"] > selected_dense["val"]["AUC"]:
                selected_dense = {"C": C, "R_cap": R, "val": v}
                selected_dense["_w"] = clf.coef_[0].copy()
                selected_dense["_w0"] = float(clf.intercept_[0])
    R = selected_dense["R_cap"]
    AtrR, AvaR, AteR = Atr[:, :R], Ava[:, :R], Ate[:, :R]
    coverage = rb.coverage[:R]
    dense_w = selected_dense["_w"]
    dense_w0 = selected_dense["_w0"]
    dense_pte = core.predict(AteR, dense_w, dense_w0)
    dense_test = core.metrics_basic(pr.yte, dense_pte)
    typical_A = typical_A_full[:R]
    mean_A = AtrR.mean(axis=0)
    dense_burden = core.audit_block(AteR, dense_w, dense_w0, pr.yte,
                                    dense_pte, tau=0.01,
                                    train_mean_A=mean_A,
                                    typical_A=typical_A)
    dense_burden["primary"] = dense_burden["typical_centered"]
    dense_direction = core.direction_recovery(AteR, dense_w, dense_w0,
                                               baseline_A=typical_A)

    # ----- sparse head grid (validation only) -----
    dense_val_AUC = selected_dense["val"]["AUC"]
    dense_val_G = selected_dense["val"]["G_mean"]
    candidates = []
    W_list, w0_list, C_list, G_list = [], [], [], []
    for gamma in SPARSE_GAMMA:
        for C in SPARSE_C:
            if gamma == 1.0 and C == 1.0 and dataset == "yelp":
                # try it; record failure if it does not converge.  The old
                # submission excluded it, which the review flags as selection
                # bias.  We keep it in the grid and report the outcome.
                pass
            try:
                w, w0 = core.fit_sparse_head(AtrR, pr.ytr, coverage, C, gamma,
                                             seed=seed)
            except Exception as exc:  # noqa: BLE001
                candidates.append({"C": C, "gamma": gamma,
                                   "failed": repr(exc)})
                continue
            if not np.all(np.isfinite(w)):
                candidates.append({"C": C, "gamma": gamma,
                                   "failed": "non-finite weights"})
                continue
            pva = core.predict(AvaR, w, w0)
            m = _candidate_metrics(pr.yva, pva, AvaR, w, w0,
                                   typical_A=typical_A)
            m["solver_fit"] = dict(core.fit_sparse_head.last_info)
            m.update({"C": C, "gamma": gamma, "val": {
                "AUC": m["AUC"], "AP": m["AP"],
                "F1_macro": m["F1_macro"], "G_mean": m["G_mean"]},
                "val_alert": {
                    "material_median": m["material_median_typical"],
                    "material_median_raw": m["material_median_raw"],
                    "material_median_typical": m["material_median_typical"]}})
            candidates.append(m)
            W_list.append(w)
            w0_list.append(w0)
            C_list.append(C)
            G_list.append(gamma)
    # Only converged candidates with validation metrics are eligible for selection.
    valid = [c for c in candidates
             if "val" in c and c.get("solver_fit", {}).get("converged", True)]
    if not valid:
        raise RuntimeError("No converged sparse-head candidates available for selection")
    feasible = [c for c in valid
                if c["val"]["AUC"] >= dense_val_AUC - 0.005
                and c["val"]["G_mean"] >= dense_val_G - 0.02]
    pool = feasible if feasible else valid
    if feasible:
        chosen = min(pool, key=lambda c: (
            c["val_alert"]["material_median"], c["n_effective"],
            -c["val"]["AUC"], -c["val"]["G_mean"], c["gamma"], c["C"]))
    else:
        chosen = min(pool, key=lambda c: (
            -c["val"]["AUC"], -c["val"]["G_mean"],
            c["val_alert"]["material_median"], c["n_effective"],
            c["gamma"], c["C"]))
    # recover chosen weights
    idx = [i for i, c in enumerate(valid)
           if c["C"] == chosen["C"] and c["gamma"] == chosen["gamma"]][0]
    sparse_w = W_list[idx]
    sparse_w0 = w0_list[idx]
    sparse_pte = core.predict(AteR, sparse_w, sparse_w0)
    sparse_test = core.metrics_basic(pr.yte, sparse_pte)
    sparse_rank = core.ranking_metrics(pr.yte, sparse_pte)
    sparse_burden = core.audit_block(AteR, sparse_w, sparse_w0, pr.yte,
                                     sparse_pte, tau=0.01,
                                     train_mean_A=mean_A,
                                     typical_A=typical_A)
    sparse_burden["primary"] = sparse_burden["typical_centered"]
    sparse_direction = core.direction_recovery(AteR, sparse_w, sparse_w0,
                                                baseline_A=typical_A)

    # display load (atypical antecedents of material rules among alerts)
    # modal term per feature from the training split
    mem = np.exp(-0.5 * ((pr.Vtr[:, :, None] - rb.centers[None])
                         / rb.sigmas_eff[None]) ** 2)
    modal = mem.argmax(axis=2)
    # each training sample's modal cell; modal term per feature = majority
    modal_term = np.array([np.bincount(modal[:, f], minlength=3).argmax()
                           for f in range(modal.shape[1])])
    atop = (rb.antes[:R] != modal_term[None, :]).sum(axis=1)
    alert_mask = sparse_pte > 0.5
    if alert_mask.any():
        contrib = (AteR[alert_mask] - typical_A[None, :]) * sparse_w
        material = np.abs(contrib) > 0.01
        terms_per_alert = (material @ atop).astype(float)
        terms_med = float(np.median(terms_per_alert))
    else:
        terms_med = 0.0

    # rule quality summary
    n = rb.support[:R]
    out = {
        "dataset": pr.dataset, "seed": seed, "split": split,
        "protocol": {
            "width": "effective sigma = sqrt(F)*sigma (F=16)",
            "activation": "product t-norm at effective width",
            "rule_quality": "support-based coverage; beta-shrunk consequent/confidence",
            "sparse_grid": {"C": SPARSE_C, "gamma": SPARSE_GAMMA},
            "dense_grid": {"C": DENSE_C, "R": DENSE_R},
            "selection_tolerances": {"AUC": 0.005, "G_mean": 0.02},
            "threshold_gmean": 0.5,
        },
        "split_audit": pr.split_audit,
        "reference": {
            "primary": "typical_profile (coordinate-wise median of training inputs)",
            "mean_activation": "also reported as a sensitivity",
            "typical_x": typical_x.tolist(),
            "typical_reference_logit_dense": float(dense_w0 + np.dot(typical_A, dense_w)),
            "typical_reference_logit_sparse": float(sparse_w0 + np.dot(typical_A, sparse_w)),
            "mean_reference_logit_dense": float(dense_w0 + np.dot(mean_A, dense_w)),
            "mean_reference_logit_sparse": float(sparse_w0 + np.dot(mean_A, sparse_w)),
        },
        "features": {"top8": pr.top8.tolist(), "top4": pr.top4.tolist(),
                     "keep": pr.keep.tolist(), "names": pr.feature_names},
        "rule_base": {
            "n_rules": int(rb.antes.shape[0]),
            "n_selected_R": int(R),
            "support_median": float(np.median(n)),
            "support_mean": float(np.mean(n)),
            "share_support_1": float(np.mean(n == 1)),
            "share_support_le2": float(np.mean(n <= 2)),
            "coverage_median": float(np.median(coverage)),
            "coverage_median_percent": float(np.median(coverage) * 100),
            "strength_median": float(np.median(rb.strength[:R])),
        },
        "dense": {
            "selected": {"C": selected_dense["C"], "R_cap": R,
                         "val": {k: selected_dense["val"][k] for k in
                                 ("AUC", "AP", "F1_macro", "G_mean")}},
            "candidates": dense_candidates,
            "test": dense_test,
            "burden": dense_burden,
            "direction": dense_direction,
        },
        "sparse": {
            "selected": {"C": chosen["C"], "gamma": chosen["gamma"],
                         "val": chosen["val"],
                         "val_alert": chosen["val_alert"],
                         "n_effective": chosen["n_effective"],
                         "n_nonzero": chosen["n_nonzero"],
                         "solver_fit": chosen.get("solver_fit")},
            "fallback": not bool(feasible),
            "n_feasible": len(feasible),
            "n_candidates_converged": int(sum(
                1 for c in valid if c.get("solver_fit", {}).get("converged", True))),
            "all_candidates_converged": bool(all(
                c.get("solver_fit", {}).get("converged", True) for c in valid)),
            "candidates": candidates,
            "test": sparse_test,
            "ranking": sparse_rank,
            "burden": sparse_burden,
            "direction": sparse_direction,
            "display_load": {"terms_per_alert_median": terms_med,
                             "terms_per_alert_mean": float(terms_per_alert.mean())
                             if alert_mask.any() else 0.0},
        },
        "runtime_sec": round(time.time() - t0, 1),
    }
    # save compact per-sample scores and candidate weights for later analyses
    outdir = os.path.join(core.ROOT, "results", "revision", dataset, split)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"seed{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=_safe)
    np.savez_compressed(
        os.path.join(outdir, f"seed{seed}.npz"),
        yte=pr.yte, yva=pr.yva,
        p_dense_test=dense_pte, p_sparse_test=sparse_pte,
        p_dense_val=core.predict(AvaR, dense_w, dense_w0),
        p_sparse_val=core.predict(AvaR, sparse_w, sparse_w0),
        dense_w=dense_w, dense_w0=dense_w0,
        sparse_w=sparse_w, sparse_w0=sparse_w0,
        candidate_W=np.array(W_list), candidate_w0=np.array(w0_list),
        candidate_C=np.array(C_list), candidate_gamma=np.array(G_list),
        typical_x=typical_x, typical_A=typical_A,
        typical_A_full=typical_A_full,
    )
    print(json.dumps({
        "dataset": dataset, "seed": seed, "split": split,
        "dense": {"C": selected_dense["C"], "R": R,
                  "test_AUC": dense_test["AUC"], "test_AP": dense_test["AP"]},
        "sparse": {"C": chosen["C"], "gamma": chosen["gamma"],
                   "test_AUC": sparse_test["AUC"],
                   "test_AP": sparse_test["AP"],
                   "material_median_typical": sparse_burden["material_median_typical"],
                   "all_candidates_converged": out["sparse"]["all_candidates_converged"],
                   "material_median_raw": sparse_burden["material_median"],
                   "material_median_mean_centered":
                       sparse_burden.get("material_median_centered"),
                   "direction_top8": sparse_direction["8"]["direction"],
                   "median_k_to_0.1": sparse_direction["median_k_to_0.1"],
                   "terms_median": terms_med,
                   "fallback": not bool(feasible)},
        "runtime": out["runtime_sec"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["yelp", "amazon"])
    ap.add_argument("seed", type=int)
    ap.add_argument("split", choices=["random", "user_disjoint"])
    args = ap.parse_args()
    main(args.dataset, args.seed, args.split)
