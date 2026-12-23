# -*- coding: utf-8 -*-
"""Rule-table audit under the effective-width / support semantics.

Usage:
    python code/revision/rule_audit.py yelp random 42 dense
    python code/revision/rule_audit.py yelp user_disjoint 42 sparse
"""
import argparse
import json
import os
import sys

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

LING = ["low", "mid", "high"]


def main(dataset, split, seed, head):
    ds = core.load_dataset(dataset)
    j = json.load(open(os.path.join(core.ROOT, "results", "revision", dataset,
                                    split, f"seed{seed}.json")))
    z = np.load(os.path.join(core.ROOT, "results", "revision", dataset,
                             split, f"seed{seed}.npz"), allow_pickle=True)
    pr = core.prepare(ds, seed, disjoint=(split == "user_disjoint"))
    centers, sigmas = core.fit_mfs(pr.Vtr, seed=seed)
    R = int(j["dense"]["selected"]["R_cap"])
    rb = core.build_rule_base(pr.Vtr, pr.ytr, centers, sigmas, R_cap=R)
    names = j["features"]["names"]
    Atr = core.activations(pr.Vtr, rb)
    Ate = core.activations(pr.Vte, rb)
    w = z[f"{head}_w"].astype(float)
    w0 = float(z[f"{head}_w0"])
    base_rate = float(pr.ytr.mean())
    shrunk_c, shrunk_k, raw_c = core.alpha_shrunk_stats(
        rb.n0, rb.n1, base_rate, alpha=1.0)
    shrunk5_c, shrunk5_k, _ = core.alpha_shrunk_stats(
        rb.n0, rb.n1, base_rate, alpha=5.0)
    is_graph = np.array([("_nb_" in n) or n.startswith("deg_") for n in names])
    graph_high_any = np.array([
        bool(np.any(rb.antes[r, is_graph] == 2)) for r in range(rb.antes.shape[0])
    ])
    mean_fire = Atr.mean(axis=0)
    # modal term per feature
    mem = np.exp(-0.5 * ((pr.Vtr[:, :, None] - rb.centers[None])
                         / rb.sigmas_eff[None]) ** 2)
    modal = mem.argmax(axis=2)
    modal_term = np.array([np.bincount(modal[:, f], minlength=3).argmax()
                           for f in range(modal.shape[1])])
    # membership for term-satisfaction counts at test
    mem_te = np.exp(-0.5 * ((pr.Vte[:, :, None] - rb.centers[None])
                            / rb.sigmas_eff[None]) ** 2)
    def display_ante(r):
        return " AND ".join(
            f"{names[f]}={LING[rb.antes[r, f]]}" for f in range(len(names))
            if rb.antes[r, f] != modal_term[f])
    importance = np.abs(w) * mean_fire
    order = np.argsort(-importance)[:10]
    prob_te = core.predict(Ate, w, w0)
    alert_mask = prob_te > 0.5
    top = []
    for idx in order:
        # terms satisfied (membership >= .5) on all test rows vs. on test alerts
        # of this head (probability > 0.5); Table 7 uses the *_alerts fields.
        sat = 0
        for f in range(len(names)):
            sat = sat + (mem_te[:, f, rb.antes[idx, f]] >= 0.5)
        sat_al = sat[alert_mask]
        top.append({
            "rule_index": int(idx),
            "atypical_antecedent": display_ante(int(idx)),
            "c_raw": round(float(rb.n1[idx] / max(rb.support[idx], 1)), 3),
            "c_shrunk": round(float(shrunk_c[idx]), 3),
            "kappa_raw": round(float(abs(rb.n1[idx] - rb.n0[idx])
                                     / max(rb.support[idx], 1)), 3),
            "kappa_shrunk": round(float(shrunk_k[idx]), 3),
            "support": int(rb.support[idx]),
            "coverage_percent": round(100 * rb.coverage[idx], 4),
            "mean_firing": round(float(mean_fire[idx]), 4),
            "head_weight": round(float(w[idx]), 3),
            "median_terms_satisfied_test": float(np.median(sat)),
            "mean_terms_satisfied_test": round(float(sat.mean()), 3),
            "median_terms_satisfied_alerts": float(np.median(sat_al)),
            "mean_terms_satisfied_alerts": round(float(sat_al.mean()), 4),
        })
    # global rule-base profile: confident fraud/non-fraud (raw and shrunk)
    def profile(c, k):
        fraud = (c > 0.6) & (k > 0.3)
        nonfraud = (c < 0.4) & (k > 0.3)
        out = {
            "n_rules": len(c),
            "n_confident_fraud": int(fraud.sum()),
            "n_confident_nonfraud": int(nonfraud.sum()),
            "share_graph_high_confident_fraud": round(
                float(graph_high_any[fraud].mean()) if fraud.any() else 0.0, 4),
            "share_graph_high_confident_nonfraud": round(
                float(graph_high_any[nonfraud].mean()) if nonfraud.any() else 0.0, 4),
            "share_graph_high_all_rules": round(float(graph_high_any.mean()), 4),
        }
        # term-level graph profile for confident fraud
        vals = rb.antes[fraud][:, is_graph].ravel()
        if vals.size:
            out["graph_term_low_share_confident_fraud"] = round(float((vals == 0).mean()), 4)
            out["graph_term_mid_share_confident_fraud"] = round(float((vals == 1).mean()), 4)
            out["graph_term_high_share_confident_fraud"] = round(float((vals == 2).mean()), 4)
        return out
    profile_raw = profile(rb.n1 / np.maximum(rb.support, 1),
                          np.abs(rb.n1 - rb.n0) / np.maximum(rb.support, 1))
    profile_shrunk = profile(shrunk_c, shrunk_k)
    profile_shrunk5 = profile(shrunk5_c, shrunk5_k)
    out = {
        "dataset": dataset, "split": split, "seed": seed, "head": head,
        "alert_definition": f"{head} head test probability > 0.5",
        "n_test_alerts": int(alert_mask.sum()),
        "selected": j[head]["selected"],
        "base_rate": round(base_rate, 4),
        "top10_by_importance": top,
        "top10_share_with_RUR_x23_low": round(float(np.mean([
            ("RUR_nb_x23" in r["atypical_antecedent"]
             and "RUR_nb_x23=low" in r["atypical_antecedent"])
            for r in top])), 2) if top else 0.0,
        "profile_raw": profile_raw,
        "profile_shrunk_alpha1": profile_shrunk,
        "profile_shrunk_alpha5": profile_shrunk5,
        "support": {
            "median": float(np.median(rb.support)),
            "share_1": float(np.mean(rb.support == 1)),
            "share_le2": float(np.mean(rb.support <= 2)),
            "coverage_median_percent": round(100 * float(np.median(rb.coverage)), 4),
        },
    }
    path = os.path.join(core.ROOT, "results", "revision", dataset, split,
                        f"rule_audit_{head}_seed{seed}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("saved ->", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["yelp", "amazon"])
    ap.add_argument("split", choices=["random", "user_disjoint"])
    ap.add_argument("seed", type=int)
    ap.add_argument("head", choices=["dense", "sparse"])
    args = ap.parse_args()
    main(args.dataset, args.split, args.seed, args.head)
