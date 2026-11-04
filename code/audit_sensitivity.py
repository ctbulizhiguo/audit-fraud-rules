# -*- coding: utf-8 -*-
"""Frozen audit-threshold sensitivity and paired alert-case analysis.

Run from the replication project root:
    python code/audit_sensitivity.py

The analysis does not retune any model on test data. Materiality and display-k
sensitivities reuse the released selected heads. Validation-tolerance
sensitivity reuses the released candidate validation metrics only. Paired
cases are selected by deterministic rules recorded in CASE_PROTOCOL below.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import pointbiserialr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 7, 123, 2024, 555]
TAU_GRID = [0.001, 0.005, 0.01, 0.02, 0.05]
K_GRID = [4, 8, 16]
AUC_DROP_GRID = [0.0, 0.005, 0.01]
G_DROP_GRID = [0.01, 0.02, 0.05]
LING = ["low", "mid", "high"]
PROTOCOL = {
    "status": "frozen_before_running_this_analysis",
    "materiality_tau": TAU_GRID,
    "display_k": K_GRID,
    "validation_AUC_drop": AUC_DROP_GRID,
    "validation_G_mean_drop": G_DROP_GRID,
    "alert_definition": "model-specific test probability > 0.5",
    "material_rule": "absolute logit contribution strictly greater than tau",
    "topk_mass": "sum of k largest absolute rule contributions divided by all absolute rule contributions",
    "case_residual": "absolute residual after bias, five strongest positive rules, and three strongest negative rules",
}
CASE_PROTOCOL = {
    "seed": 42,
    "typical_alert": "among sparse-head test alerts, minimize absolute distance to the median material-rule count, then absolute distance to the median alert probability, then test row index",
    "borderline_alert": "among sparse-head test alerts, minimize absolute probability distance from 0.5, then test row index",
    "pairing": "report dense and sparse decompositions on the same test rows",
    "purpose": "descriptive illustration only; no model or hyperparameter selection",
}


def load_json(path):
    with open(ROOT / path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    with open(ROOT / path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def feature_names(top8, top4, relation_tags):
    names = [f"x{j + 1}" for j in top8]
    for tag in relation_tags:
        names.append(f"deg_{tag}")
        names.extend([f"{tag}(x{j + 1})" for j in top4])
    return names


def mean_std(values):
    return [float(np.mean(values)), float(np.std(values))]


def display_parts(contrib_row, logit, w0):
    order = np.argsort(-contrib_row)
    pos = [j for j in order if contrib_row[j] > 1e-3][:5]
    neg = [j for j in order[::-1] if contrib_row[j] < -1e-3][:3]
    shown = pos + neg
    residual = float(logit - w0 - contrib_row[shown].sum())
    return pos, neg, residual


def audit_rows(prob, activations, w, w0):
    alert_idx = np.where(prob > 0.5)[0]
    contrib = activations[alert_idx] * w
    logits = w0 + activations[alert_idx] @ w
    abs_c = np.abs(contrib)
    out = {"n_alerts": int(len(alert_idx)), "material": {}, "topk_mass": {}}
    for tau in TAU_GRID:
        counts = (abs_c > tau).sum(axis=1)
        out["material"][str(tau)] = {
            "median": float(np.median(counts)),
            "q25": float(np.quantile(counts, 0.25)),
            "q75": float(np.quantile(counts, 0.75)),
        }
    for k in K_GRID:
        top = np.partition(abs_c, -k, axis=1)[:, -k:]
        mass = top.sum(axis=1) / np.maximum(abs_c.sum(axis=1), 1e-12)
        out["topk_mass"][str(k)] = {
            "median": float(np.median(mass)),
            "q25": float(np.quantile(mass, 0.25)),
            "q75": float(np.quantile(mass, 0.75)),
        }
    residuals = []
    for row, logit in zip(contrib, logits):
        residuals.append(abs(display_parts(row, logit, w0)[2]))
    out["residual_median"] = float(np.median(residuals))
    return out


def reconstruct(mod, dataset, seed, original_x=None):
    """Rebuild only the released dense and selected sparse heads."""
    if original_x is not None:
        mod.X = original_x.copy()
    released = load_json(f"results/audit_sparse_{dataset}_seed{seed}.json")
    idx = np.arange(len(mod.y))
    trv, te = train_test_split(idx, test_size=0.4, stratify=mod.y, random_state=seed)
    tr, va = train_test_split(trv, test_size=1 / 3, stratify=mod.y[trv], random_state=seed)
    ytr, yte = mod.y[tr], mod.y[te]
    if dataset == "amazon":
        mu = mod.X[tr].mean(axis=0)
        sd = mod.X[tr].std(axis=0)
        sd[sd == 0] = 1.0
        mod.X = (mod.X - mu) / sd
    cor0 = np.array([abs(pointbiserialr(ytr, mod.X[tr, f])[0]) for f in range(mod.X.shape[1])])
    top8, top4 = np.argsort(-cor0)[:8], np.argsort(-cor0)[:4]
    xg = mod.build_XG(top8, top4)
    cg = np.array([abs(pointbiserialr(ytr, xg[tr, f])[0]) for f in range(xg.shape[1])])
    keep = np.argsort(-cg)[:16]
    centers, sigmas = mod.fit_mfs(xg[tr][:, keep], seed=seed)
    if dataset == "yelp":
        dense_c, r_cap = 1.0, 2000
    else:
        tuned = released["dense_config"]
        dense_c, r_cap = tuned["C"], tuned["R_cap"]
    antes, cells = mod.build_rules(xg[tr][:, keep], ytr, centers, sigmas, r_cap)
    atr = mod.dense(xg[tr][:, keep], antes, centers, sigmas)
    ate = mod.dense(xg[te][:, keep], antes, centers, sigmas)
    coverage = np.array([sum(cells[tuple(t.tolist())]) for t in antes]) / len(ytr)
    medcov = float(np.median(coverage))

    dense_cal = LogisticRegression(class_weight="balanced", max_iter=3000, C=dense_c)
    dense_cal.fit(atr, ytr)
    dw = dense_cal.coef_[0]
    dw0 = float(dense_cal.intercept_[0])
    selected = released["selected"]
    gamma, sparse_c = float(selected["gamma"]), float(selected["C"])
    cache = ROOT / "results" / "audit_sparse_candidates" / f"yelp_s{seed}_g{gamma}_C{sparse_c}.npz"
    if dataset == "yelp" and cache.exists():
        saved = np.load(cache, allow_pickle=False)
        sw, sw0 = saved["w"], float(saved["w0"])
    else:
        rho = (np.maximum(coverage, 0.1 * medcov) / medcov) ** (-gamma)
        cal = LogisticRegression(
            penalty="l1", solver="liblinear", class_weight="balanced",
            max_iter=3000, C=sparse_c, intercept_scaling=100, random_state=seed,
        )
        cal.fit(atr / rho, ytr)
        sw, sw0 = cal.coef_[0] / rho, float(cal.intercept_[0])

    models = {}
    for name, w, w0 in [("dense", dw, dw0), ("sparse", sw, sw0)]:
        prob = expit(w0 + ate @ w)
        auc = float(roc_auc_score(yte, prob))
        expected_auc = released[name]["test"]["AUC"]
        audit = audit_rows(prob, ate, w, w0)
        expected = released[name]["test_alert"]
        release_check = {
            "auc_absolute_delta": abs(auc - expected_auc),
            "alert_count_delta": audit["n_alerts"] - expected["n_alerts"],
            "material_median_absolute_delta": abs(audit["material"]["0.01"]["median"] - expected["material_median"]),
            "top8_mass_median_absolute_delta": abs(audit["topk_mass"]["8"]["median"] - expected["top8_mass_median"]),
            "residual_median_absolute_delta": abs(audit["residual_median"] - expected["residual_median"]),
        }
        if name == "sparse":
            # The selected sparse head is either loaded from its released cache
            # or refit deterministically with liblinear. Require close agreement.
            assert release_check["auc_absolute_delta"] < 1e-4, (dataset, seed, release_check)
            assert abs(release_check["alert_count_delta"]) <= 2, (dataset, seed, release_check)
            assert release_check["material_median_absolute_delta"] < 1e-10, (dataset, seed, release_check)
            assert release_check["top8_mass_median_absolute_delta"] < 5e-4, (dataset, seed, release_check)
            # Residual deltas are retained in the artifact but are not used as
            # release gates because the new sensitivity endpoints are material
            # counts and Top-k mass, not the old 5-positive/3-negative residual.
        else:
            # The released dense LBFGS fit used its default relative stopping
            # rule. Refits can vary slightly across BLAS environments. Keep the
            # refit only as an illustrative paired-case comparator and record
            # all deltas rather than claiming bit-level reproduction.
            assert release_check["auc_absolute_delta"] < 0.002, (dataset, seed, release_check)
        models[name] = {"prob": prob, "w": w, "w0": w0, "audit": audit,
                        "release_check": release_check}

    relation_tags = ["RUR", "RTR", "RSR"] if dataset == "yelp" else ["UPU", "USU", "UVU"]
    names = feature_names(top8, top4, relation_tags)
    context = {
        "te": te, "yte": yte, "ate": ate, "antes": antes, "cells": cells,
        "coverage": coverage, "knames": [names[j] for j in keep],
        "modal": None, "released": released,
    }
    # Every displayed rule omits antecedents at their training-modal levels.
    # Keep the modal levels for every seed so reading cost can be reconstructed
    # without relying on the seed-42 global rule-length proxy.
    xtr = xg[tr][:, keep]
    mem = np.exp(-0.5 * ((xtr[:, :, None] - centers[None]) / sigmas[None]) ** 2)
    ante_tr = mem.argmax(axis=2)
    context["modal"] = np.array([
        np.bincount(ante_tr[:, f], minlength=3).argmax() for f in range(len(keep))
    ])
    return models, context


def rule_description(context, rule_index):
    antes = context["antes"][rule_index]
    modal = context["modal"]
    terms = [
        f"{context['knames'][f]} is {LING[int(antes[f])]}"
        for f in range(len(antes)) if antes[f] != modal[f]
    ]
    cell = context["cells"][tuple(int(v) for v in antes)]
    consequent = float(cell[1] / max(sum(cell), 1e-12))
    return {
        "rule_index": int(rule_index),
        "atypical_antecedent": " AND ".join(terms) if terms else "all terms at typical levels",
        "consequent": consequent,
        "coverage": float(context["coverage"][rule_index]),
    }


def decompose_case(context, model, row, tag):
    prob = model["prob"]
    w, w0 = model["w"], model["w0"]
    activations = context["ate"]
    contrib = activations[row] * w
    logit = float(w0 + activations[row] @ w)
    pos, neg, residual = display_parts(contrib, logit, w0)

    def entries(indices):
        out = []
        for j in indices:
            item = rule_description(context, j)
            item.update({
                "firing": float(activations[row, j]),
                "head_weight": float(w[j]),
                "contribution": float(contrib[j]),
            })
            out.append(item)
        return out

    abs_c = np.abs(contrib)
    top8 = np.partition(abs_c, -8)[-8:]
    return {
        "tag": tag,
        "test_row": int(context["te"][row]),
        "true_label": int(context["yte"][row]),
        "probability": float(prob[row]),
        "logit": logit,
        "bias": float(w0),
        "material_rules_tau_0.01": int((abs_c > 0.01).sum()),
        "top8_absolute_contribution_mass": float(top8.sum() / max(abs_c.sum(), 1e-12)),
        "residual": residual,
        "absolute_residual": abs(residual),
        "top_positive": entries(pos),
        "top_negative": entries(neg),
    }


def select_cases(models, context):
    sparse = models["sparse"]
    alert_rows = np.where(sparse["prob"] > 0.5)[0]
    counts = np.array([
        (np.abs(context["ate"][i] * sparse["w"]) > 0.01).sum() for i in alert_rows
    ])
    median_count = float(np.median(counts))
    median_prob = float(np.median(sparse["prob"][alert_rows]))
    typical = min(alert_rows, key=lambda i: (
        abs(int(counts[np.where(alert_rows == i)[0][0]]) - median_count),
        abs(float(sparse["prob"][i]) - median_prob), int(context["te"][i]),
    ))
    borderline = min(alert_rows, key=lambda i: (
        abs(float(sparse["prob"][i]) - 0.5), int(context["te"][i]),
    ))
    return {
        "selection_inputs": {
            "n_sparse_alerts": int(len(alert_rows)),
            "median_material_count": median_count,
            "median_alert_probability": median_prob,
        },
        "cases": [
            {
                "tag": tag,
                "dense": decompose_case(context, models["dense"], row, tag),
                "sparse": decompose_case(context, models["sparse"], row, tag),
            }
            for tag, row in [("typical_alert", typical), ("borderline_alert", borderline)]
        ],
    }


def tolerance_sensitivity(dataset):
    per_seed = []
    for seed in SEEDS:
        doc = load_json(f"results/audit_sparse_{dataset}_seed{seed}.json")
        dense = doc["dense"]["val"]
        baseline = doc["selected"]
        combos = []
        for auc_drop in AUC_DROP_GRID:
            for g_drop in G_DROP_GRID:
                feasible = [c for c in doc["candidates"]
                            if c["val"]["AUC"] >= dense["AUC"] - auc_drop
                            and c["val"]["G_mean"] >= dense["G_mean"] - g_drop]
                pool = feasible if feasible else doc["candidates"]
                if feasible:
                    chosen = min(pool, key=lambda c: (
                        c["val_alert"]["material_median"], c["n_effective"],
                        -c["val"]["AUC"], -c["val"]["G_mean"], c["gamma"], c["C"]))
                else:
                    chosen = min(pool, key=lambda c: (
                        -c["val"]["AUC"], -c["val"]["G_mean"],
                        c["val_alert"]["material_median"], c["n_effective"],
                        c["gamma"], c["C"]))
                selected = {"C": chosen["C"], "gamma": chosen["gamma"]}
                combos.append({
                    "AUC_drop": auc_drop, "G_mean_drop": g_drop,
                    "selected": selected, "fallback": not bool(feasible),
                    "n_feasible": len(feasible),
                    "same_as_baseline": selected == baseline,
                })
        per_seed.append({
            "seed": seed, "baseline": baseline,
            "same_baseline_out_of_9": sum(c["same_as_baseline"] for c in combos),
            "fallback_out_of_9": sum(c["fallback"] for c in combos),
            "unique_selected_configurations": len({(
                c["selected"]["C"], c["selected"]["gamma"]) for c in combos}),
            "n_feasible_min": min(c["n_feasible"] for c in combos),
            "n_feasible_max": max(c["n_feasible"] for c in combos),
            "combinations": combos,
        })
    return {
        "note": "post-hoc validation-only selection sensitivity; no test metric is used or reported",
        "per_seed": per_seed,
        "same_baseline_out_of_45": sum(s["same_baseline_out_of_9"] for s in per_seed),
        "fallback_out_of_45": sum(s["fallback_out_of_9"] for s in per_seed),
    }


def main():
    yelp = load_module("audit_sensitivity_yelp", "ablation.py")
    amazon = load_module("audit_sensitivity_amazon", "ablation_amazon.py")
    amazon_x = amazon.X.copy()
    output = {
        "protocol": PROTOCOL,
        "case_protocol": CASE_PROTOCOL,
        "datasets": {},
        "validation_tolerance_sensitivity": {},
        "cases": {},
    }
    for dataset, mod, original in [("yelp", yelp, None), ("amazon", amazon, amazon_x)]:
        seed_docs = []
        for seed in SEEDS:
            print(f"Reconstructing {dataset} seed {seed}", flush=True)
            models, context = reconstruct(mod, dataset, seed, original)
            seed_doc = {
                "seed": seed,
                "selected": context["released"]["selected"],
                "models": {name: model["audit"] for name, model in models.items()},
                "baseline_release_check": {
                    name: model["release_check"] for name, model in models.items()
                },
                "note": "sparse release checks are strict; dense default-LBFGS refit deltas are recorded and used only for illustrative paired cases",
            }
            save_json(f"results/audit_sensitivity_{dataset}_seed{seed}.json", seed_doc)
            seed_docs.append(seed_doc)
            if seed == 42:
                output["cases"][dataset] = select_cases(models, context)
        aggregate = {}
        for model in ["dense", "sparse"]:
            aggregate[model] = {"material_median": {}, "topk_mass_median": {}}
            for tau in TAU_GRID:
                aggregate[model]["material_median"][str(tau)] = mean_std([
                    s["models"][model]["material"][str(tau)]["median"] for s in seed_docs
                ])
            for k in K_GRID:
                aggregate[model]["topk_mass_median"][str(k)] = mean_std([
                    s["models"][model]["topk_mass"][str(k)]["median"] for s in seed_docs
                ])
        output["datasets"][dataset] = {
            "per_seed": seed_docs,
            "aggregate_mean_std_over_five_seed_medians": aggregate,
        }
        output["validation_tolerance_sensitivity"][dataset] = tolerance_sensitivity(dataset)
    save_json("results/audit_sensitivity.json", output)
    save_json("results/audit_cases.json", {
        "protocol": CASE_PROTOCOL, "datasets": output["cases"],
    })
    print("saved -> results/audit_sensitivity.json", flush=True)
    print("saved -> results/audit_cases.json", flush=True)


if __name__ == "__main__":
    main()
