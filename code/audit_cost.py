# -*- coding: utf-8 -*-
"""Direct per-alert reading-load reconstruction on YelpChi.

For each released seed and each model's own test alerts (probability > 0.5),
this script counts the items in the displayed audit record directly:

* FIS: non-modal antecedents of every material rule (|w_r a_r(x)| > 0.01);
* L1-LR: material standardized feature terms (|w_f z_f(x)| > 0.01);
* DT: actual splits on the root-to-leaf path.

The reported summaries are means and standard deviations over five per-seed
medians. No marginal rule count is multiplied by a global mean rule length.
The configurations are frozen in the released artifacts. Sparse FIS heads are
loaded from their released caches when available; dense heads, the selected
L1-LR head, and the selected-depth DT are deterministically refit solely to
reconstruct their displays. Release checks are recorded in the output.

Outputs: results/audit_cost.json
Usage from replication/: python code/audit_cost.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

import audit_controls as controls
import audit_sensitivity as sensitivity

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEEDS = [42, 7, 123, 2024, 555]
TAU = 0.01


def load(path):
    with open(ROOT / path, encoding="utf-8") as f:
        return json.load(f)


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return [round(float(values.mean()), 4), round(float(values.std()), 4)]


def summarize_counts(units, terms):
    units = np.asarray(units, dtype=float)
    terms = np.asarray(terms, dtype=float)
    assert units.shape == terms.shape and units.ndim == 1 and len(units) > 0
    return {
        "n_alerts": int(len(units)),
        "units_median": float(np.median(units)),
        "units_q25": float(np.quantile(units, 0.25)),
        "units_q75": float(np.quantile(units, 0.75)),
        "terms_median": float(np.median(terms)),
        "terms_q25": float(np.quantile(terms, 0.25)),
        "terms_q75": float(np.quantile(terms, 0.75)),
        "terms_per_material_unit": float(terms.sum() / units.sum()),
    }


def fis_cost(models, context):
    # A displayed rule contains only antecedents differing from their
    # training-modal levels. These lengths are fixed within a seed.
    lengths = (context["antes"] != context["modal"][None, :]).sum(axis=1)
    out = {}
    for name in ["dense", "sparse"]:
        model = models[name]
        alert_idx = np.where(model["prob"] > 0.5)[0]
        contrib = context["ate"][alert_idx] * model["w"]
        material = np.abs(contrib) > TAU
        units = material.sum(axis=1)
        terms = material @ lengths
        block = summarize_counts(units, terms)
        expected = model["audit"]["material"][str(TAU)]["median"]
        assert block["units_median"] == expected, (name, block, expected)
        block["release_check"] = model["release_check"]
        out[name] = block
    return out


def linear_cost(module, seed):
    tr, va, te, X16 = controls.local_k16(module, seed, False)
    y = module.y
    released = load(f"results/audit_l1lr_yelp_seed{seed}.json")
    mu = X16[tr].mean(axis=0)
    sd = X16[tr].std(axis=0)
    sd[sd == 0] = 1.0
    Zte = (X16[te] - mu) / sd
    cal = LogisticRegression(
        penalty="l1", solver="liblinear", class_weight="balanced",
        C=float(released["selected"]["C"]), max_iter=3000,
        intercept_scaling=100, random_state=seed,
    )
    cal.fit((X16[tr] - mu) / sd, y[tr])
    w, w0 = cal.coef_[0], float(cal.intercept_[0])
    prob = expit(w0 + Zte @ w)
    auc = float(roc_auc_score(y[te], prob))
    assert abs(auc - released["sparse"]["test"]["AUC"]) < 1e-12
    alert_idx = np.where(prob > 0.5)[0]
    units = (np.abs(Zte[alert_idx] * w) > TAU).sum(axis=1)
    block = summarize_counts(units, units)
    assert block["units_median"] == released["sparse"]["test_alert"]["material_median"]
    block["release_check"] = {"auc_absolute_delta": abs(auc - released["sparse"]["test"]["AUC"])}
    return block


def tree_cost(module, seed, depth):
    tr, va, te, X16 = controls.local_k16(module, seed, False)
    y = module.y
    dt = DecisionTreeClassifier(
        max_depth=int(depth), class_weight="balanced", random_state=seed,
    ).fit(X16[tr], y[tr])
    prob = dt.predict_proba(X16[te])[:, 1]
    auc = float(roc_auc_score(y[te], prob))
    alert_idx = np.where(prob > 0.5)[0]
    paths = dt.decision_path(X16[te][alert_idx])
    # decision_path includes the leaf; reading items are the internal splits.
    terms = np.diff(paths.indptr) - 1
    block = summarize_counts(np.ones(len(terms)), terms)
    block["reconstructed_auc"] = auc
    return block


def aggregate_rows(per_seed):
    agg = load("results/audit_sparse_yelp.json")["table"]
    controls_doc = load("results/audit_controls.json")["datasets"]["YelpChi"]
    l1lr = controls_doc["L1LR_table"]["sparse"]
    interp = load("results/interp_baselines.json")
    source = {
        "DT": ("DT", "1 tree", None, None),
        "L1LR": ("L1LR", l1lr["n_effective"][0],
                 l1lr["test_alert"]["top8_mass_median"][0],
                 l1lr["test_alert"]["residual_median"][0]),
        "FIS_dense": ("dense", agg["dense"]["n_effective"][0],
                      agg["dense"]["test_alert"]["top8_mass_median"][0],
                      agg["dense"]["test_alert"]["residual_median"][0]),
        "FIS_sparse": ("sparse", agg["sparse"]["n_effective"][0],
                       agg["sparse"]["test_alert"]["top8_mass_median"][0],
                       agg["sparse"]["test_alert"]["residual_median"][0]),
    }
    rows = {}
    for label, (key, global_base, top8, residual) in source.items():
        docs = [s[key] for s in per_seed]
        rows[label] = {
            "unit": "root-to-leaf path" if label == "DT" else
                    "feature term" if label == "L1LR" else "rule",
            "units_per_alert": mean_std([d["units_median"] for d in docs]),
            "terms_per_unit": mean_std([d["terms_per_material_unit"] for d in docs]),
            "terms_per_alert": mean_std([d["terms_median"] for d in docs]),
            "top8_mass": top8,
            "residual": residual,
            "global_base": global_base,
        }
    rows["DT"]["depth_range"] = [min(interp["DT_depth"]), max(interp["DT_depth"])]
    return rows


def main():
    module = sensitivity.load_module("audit_cost_yelp", "ablation.py")
    depths = dict(zip(SEEDS, load("results/interp_baselines.json")["DT_depth"]))
    per_seed = []
    for seed in SEEDS:
        print(f"Reconstructing direct reading loads for YelpChi seed {seed}", flush=True)
        models, context = sensitivity.reconstruct(module, "yelp", seed)
        fis = fis_cost(models, context)
        block = {
            "seed": seed,
            "dense": fis["dense"],
            "sparse": fis["sparse"],
            "L1LR": linear_cost(module, seed),
            "DT": tree_cost(module, seed, depths[seed]),
        }
        per_seed.append(block)
        # Release large activation matrices before reconstructing the next seed.
        del models, context, fis
    dt_aucs = [s["DT"]["reconstructed_auc"] for s in per_seed]
    released_dt_auc = load("results/interp_baselines.json")["table"]["DT"]["AUC"][0]
    dt_auc_check = {
        "per_seed_reconstructed": dt_aucs,
        "reconstructed_mean": float(np.mean(dt_aucs)),
        "released_rounded_mean": released_dt_auc,
        "mean_absolute_delta": abs(float(np.mean(dt_aucs)) - released_dt_auc),
    }
    assert dt_auc_check["mean_absolute_delta"] < 5e-5, dt_auc_check
    out = {
        "dataset": "YelpChi",
        "DT_release_check": dt_auc_check,
        "protocol": {
            "alerts": "each model's own test cases with predicted probability > 0.5",
            "summary": "mean and population standard deviation over five per-seed medians",
            "FIS_terms": "sum of non-training-modal antecedents over rules with |w_r a_r(x)| > 0.01",
            "L1LR_terms": "number of standardized features with |w_f z_f(x)| > 0.01",
            "DT_terms": "actual internal splits on the predicted root-to-leaf path",
            "calculation": "direct per-alert sums; no multiplication of marginal count and length summaries",
            "configuration": "released seeds, splits, selected heads and DT depths; test data used only for frozen-model evaluation",
            "interpretation_boundary": "feature terms, fuzzy antecedents and tree splits are descriptive display items, not interchangeable effort units or measured auditor time",
        },
        "per_seed": per_seed,
        "rows": aggregate_rows(per_seed),
    }
    with open(RES / "audit_cost.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out["rows"], indent=2, ensure_ascii=False), flush=True)
    print("saved -> results/audit_cost.json", flush=True)


if __name__ == "__main__":
    main()
