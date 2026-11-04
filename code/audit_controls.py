# -*- coding: utf-8 -*-
"""Same-input L1-LR control and paired uncertainty for the audit study.

The control uses exactly the k16 columns, splits, class weighting, C grid,
validation constraints, and selection order as the sparse FIS experiment.
The 16 selected columns are standardized with training-split statistics so
that L1 penalties and per-alert feature contributions have a common scale.
Feature terms and fuzzy-rule terms remain different explanation units.

Usage from replication/:
    python code/audit_controls.py yelp 42
    python code/audit_controls.py amazon 42
    python code/audit_controls.py merge
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import pointbiserialr, t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

SEEDS = [42, 7, 123, 2024, 555]
C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
DATASETS = {
    "yelp": ("YelpChi", "ablation"),
    "amazon": ("FraudAmazon", "ablation_amazon"),
}


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return [round(float(values.mean()), 6), round(float(values.std()), 6)]


def paired_interval(values, confidence=0.95):
    """Paired seed-level t interval; five splits, not five domains."""
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    half = 0.0 if len(values) < 2 or sd == 0 else float(
        student_t.ppf(0.5 + confidence / 2, len(values) - 1)
        * sd / np.sqrt(len(values)))
    return {
        "values": [round(float(v), 6) for v in values],
        "mean": round(mean, 6),
        "sample_std": round(sd, 6),
        "ci95": [round(mean - half, 6), round(mean + half, 6)],
    }


def local_k16(module, seed, standardize_raw):
    """Reproduce the published train-only k16 construction without globals."""
    X = module.X.copy()
    y = module.y
    idx = np.arange(len(y))
    trv, te = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=1 / 3, stratify=y[trv], random_state=seed)
    ytr = y[tr]
    if standardize_raw:
        mu = X[tr].mean(axis=0)
        sd = X[tr].std(axis=0)
        sd[sd == 0] = 1.0
        X = (X - mu) / sd
    cor0 = np.array([abs(pointbiserialr(ytr, X[tr, f])[0]) for f in range(X.shape[1])])
    top8 = np.argsort(-cor0)[:8]
    top4 = np.argsort(-cor0)[:4]
    feats = []
    for logdeg, dinv, graph in module.DEG.values():
        feats.append(logdeg)
        neighbors = dinv @ graph @ X[:, top4]
        feats.extend([neighbors[:, j] for j in range(4)])
    XG = np.column_stack([X[:, top8]] + feats)
    cg = np.array([abs(pointbiserialr(ytr, XG[tr, f])[0]) for f in range(XG.shape[1])])
    keep = np.argsort(-cg)[:16]
    return tr, va, te, XG[:, keep]


def run_seed(dataset_key, seed):
    t0 = time.time()
    dataset, module_name = DATASETS[dataset_key]
    module = __import__(module_name)
    tr, va, te, X16 = local_k16(module, seed, dataset_key == "amazon")
    y = module.y
    ytr, yva, yte = y[tr], y[va], y[te]
    mu = X16[tr].mean(axis=0)
    sd = X16[tr].std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X16 - mu) / sd
    Ztr, Zva, Zte = Z[tr], Z[va], Z[te]

    dense_cal = LogisticRegression(class_weight="balanced", max_iter=3000, C=1.0)
    dense_cal.fit(Ztr, ytr)
    dw = dense_cal.coef_[0]
    dw0 = float(dense_cal.intercept_[0])
    pva_dense = dense_cal.predict_proba(Zva)[:, 1]
    pte_dense = dense_cal.predict_proba(Zte)[:, 1]
    dense_val = module.model_report(yva, pva_dense)
    dense_out = {
        "val": dense_val,
        "test": module.model_report(yte, pte_dense),
        "val_alert": module.alert_audit(pva_dense, Zva, dw, dw0),
        "test_alert": module.alert_audit(pte_dense, Zte, dw, dw0),
        "n_nonzero": int(np.sum(dw != 0)),
        "n_effective": int(np.sum(np.abs(dw) > 0.01)),
    }

    candidates = []
    for C in C_GRID:
        cal = LogisticRegression(
            penalty="l1", solver="liblinear", class_weight="balanced",
            max_iter=3000, C=C, intercept_scaling=100, random_state=seed)
        cal.fit(Ztr, ytr)
        w = cal.coef_[0]
        w0 = float(cal.intercept_[0])
        pva = cal.predict_proba(Zva)[:, 1]
        candidates.append({
            "C": C,
            "val": module.model_report(yva, pva),
            "val_alert": module.alert_audit(pva, Zva, w, w0),
            "n_nonzero": int(np.sum(w != 0)),
            "n_effective": int(np.sum(np.abs(w) > 0.01)),
            "_w": w,
            "_w0": w0,
        })
    feasible = [c for c in candidates
                if c["val"]["AUC"] >= dense_val["AUC"] - 0.005
                and c["val"]["G_mean"] >= dense_val["G_mean"] - 0.02]
    pool = feasible if feasible else candidates
    if feasible:
        chosen = min(pool, key=lambda c: (
            c["val_alert"]["material_median"], c["n_effective"],
            -c["val"]["AUC"], -c["val"]["G_mean"], c["C"]))
    else:
        chosen = min(pool, key=lambda c: (
            -c["val"]["AUC"], -c["val"]["G_mean"],
            c["val_alert"]["material_median"], c["n_effective"], c["C"]))
    w, w0 = chosen["_w"], chosen["_w0"]
    pte = chosen["_model"].predict_proba(Zte)[:, 1] if "_model" in chosen else None
    if pte is None:
        from scipy.special import expit
        pte = expit(w0 + Zte @ w)
    sparse_out = {
        "val": chosen["val"],
        "test": module.model_report(yte, pte),
        "val_alert": chosen["val_alert"],
        "test_alert": module.alert_audit(pte, Zte, w, w0),
        "n_nonzero": chosen["n_nonzero"],
        "n_effective": chosen["n_effective"],
    }
    for candidate in candidates:
        candidate.pop("_w", None)
        candidate.pop("_w0", None)
    protocol = {
        "status": "validation_only_selection",
        "input": "the same train-only k16 columns as the FIS; k16 standardized by training mean/std",
        "dense_reference": "class-balanced L2 logistic regression, C=1",
        "objective": "balanced log-loss + (1/C) sum_f |w_f|",
        "C_grid": C_GRID,
        "constraints": {"AUC_drop_max": 0.005, "G_mean_drop_max": 0.02},
        "selection": "same feasibility and ordered audit-burden criteria as the sparse FIS, with feature terms replacing rule terms",
        "solver": "liblinear L1, balanced classes, intercept_scaling=100, max_iter=3000",
        "interpretation_boundary": "material feature terms and material fuzzy-rule terms are not identical audit units",
    }
    out = {
        "dataset": dataset,
        "seed": seed,
        "protocol": protocol,
        "dense": dense_out,
        "sparse": sparse_out,
        "selected": {"C": chosen["C"]},
        "fallback": not bool(feasible),
        "n_feasible": len(feasible),
        "candidates": candidates,
    }
    path = Path(f"results/audit_l1lr_{dataset_key}_seed{seed}.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"{dataset} seed {seed}: C={chosen['C']} "
          f"AUC={sparse_out['test']['AUC']:.4f} "
          f"dense={dense_out['test']['AUC']:.4f} "
          f"features={sparse_out['n_nonzero']} "
          f"material={sparse_out['test_alert']['material_median']:.1f} "
          f"({time.time() - t0:.0f}s) -> {path}", flush=True)


def flatten_table(runs):
    table = {}
    for model in ["dense", "sparse"]:
        table[model] = {}
        for split in ["val", "test"]:
            for metric in ["AUC", "F1_macro", "G_mean"]:
                table[model].setdefault(split, {})[metric] = mean_std(
                    [r[model][split][metric] for r in runs])
        for split in ["val_alert", "test_alert"]:
            for metric in ["material_median", "material_q25", "material_q75",
                           "top8_mass_median", "residual_median"]:
                table[model].setdefault(split, {})[metric] = mean_std(
                    [r[model][split][metric] for r in runs])
        for metric in ["n_nonzero", "n_effective"]:
            table[model][metric] = mean_std([r[model][metric] for r in runs])
    return table


def merge():
    output = {
        "seeds": SEEDS,
        "paired_interval_protocol": "95% paired t intervals over five seed-level differences; descriptive split uncertainty, not independent cross-domain confirmation",
        "datasets": {},
    }
    for dataset_key, (dataset, _) in DATASETS.items():
        l1_runs = [json.load(open(f"results/audit_l1lr_{dataset_key}_seed{s}.json")) for s in SEEDS]
        fis_runs = [json.load(open(f"results/audit_sparse_{dataset_key}_seed{s}.json")) for s in SEEDS]
        intervals = {"FIS_sparse_minus_dense": {}, "L1LR_sparse_minus_dense": {},
                     "FIS_sparse_minus_L1LR_sparse": {}}
        for metric in ["AUC", "F1_macro", "G_mean"]:
            intervals["FIS_sparse_minus_dense"][metric] = paired_interval([
                r["sparse"]["test"][metric] - r["dense"]["test"][metric] for r in fis_runs])
            intervals["L1LR_sparse_minus_dense"][metric] = paired_interval([
                r["sparse"]["test"][metric] - r["dense"]["test"][metric] for r in l1_runs])
            intervals["FIS_sparse_minus_L1LR_sparse"][metric] = paired_interval([
                f["sparse"]["test"][metric] - l["sparse"]["test"][metric]
                for f, l in zip(fis_runs, l1_runs)])
        for metric, block in [("material_median", "test_alert"), ("n_effective", None)]:
            for label, runs in [("FIS_sparse_minus_dense", fis_runs),
                                ("L1LR_sparse_minus_dense", l1_runs)]:
                values = []
                for r in runs:
                    sparse = r["sparse"][block][metric] if block else r["sparse"][metric]
                    dense = r["dense"][block][metric] if block else r["dense"][metric]
                    values.append(sparse - dense)
                intervals[label][metric] = paired_interval(values)
        output["datasets"][dataset] = {
            "L1LR_protocol": l1_runs[0]["protocol"],
            "L1LR_selected": [r["selected"] for r in l1_runs],
            "L1LR_fallback": [r["fallback"] for r in l1_runs],
            "L1LR_table": flatten_table(l1_runs),
            "paired_intervals": intervals,
        }
    path = Path("results/audit_controls.json")
    json.dump(output, open(path, "w"), indent=2, ensure_ascii=False)
    print(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"saved -> {path}")


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge()
    else:
        run_seed(sys.argv[1], int(sys.argv[2]))
