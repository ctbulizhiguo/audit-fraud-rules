# -*- coding: utf-8 -*-
"""Validate the released assets without downloading the raw benchmarks."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 7, 123, 2024, 555]


def load(path):
    with open(ROOT / path, encoding="utf-8") as f:
        return json.load(f)


def main():
    required_scripts = [
        "experiment_formal2.py", "experiment_amazon.py", "ablation.py",
        "ablation_amazon.py", "it2_formal.py", "it2_amazon.py",
        "gnn_baselines.py", "gnn_amazon.py", "interpretability.py",
        "audit_controls.py",
    ]
    missing = [s for s in required_scripts if not (ROOT / "code" / s).is_file()]
    assert not missing, f"Missing scripts: {missing}"

    with open(ROOT / "rules/fis_rules.csv", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = reader.fieldnames
    expected_fields = {
        "rule_index", "rule_full", "rule_atypical", "consequent",
        "confidence", "strength", "coverage", "mean_firing",
        "head_weight", "effective_importance",
    }
    assert set(fields) == expected_fields, fields
    assert len(rows) == 2000, len(rows)
    assert all(len(r["rule_full"].split(" AND ")) == 16 for r in rows)

    interp = load("results/interpretability.json")
    expected_top = [r["idx"] for r in interp["top_rules_by_importance"][:10]]
    released_top = [int(r["rule_index"]) for r in sorted(
        rows, key=lambda r: -float(r["effective_importance"]))[:10]]
    assert released_top == expected_top, (released_top, expected_top)
    baselines = interp["rule_audit_baselines"]
    assert baselines["coverage_all"]["median"] == 0.000022
    assert baselines["coverage_confident_fraud"]["median"] == 0.000018
    assert baselines["atypical_terms_all"]["mean"] == 6.7245
    assert baselines["atypical_terms_top10"]["mean"] == 3.6
    assert baselines["top10_with_RUR_x23_low"] == 8
    assert baselines["top100_with_RUR_x23_low"] == 50
    assert baselines["top100_pairwise_full_antecedent_jaccard"]["mean"] == 0.47506
    assert baselines["random_pair_full_antecedent_jaccard"]["mean"] == 0.362291
    assert interp["alert_audit"]["random8_material_expected_mass"]["median"] == 0.1429

    amazon = load("results/amazon_main_table.json")
    envelope = load("results/it2_amazon.json")
    assert amazon["tuned"] == envelope["tuned"]
    for seed, tuned in zip(SEEDS, amazon["tuned"]):
        per_seed = load(f"results/it2f_amazon_seed{seed}.json")
        assert per_seed["tuned"] == tuned
    assert abs(amazon["table"]["IT2-FIS"]["AUC"][0]
               - envelope["centroid"]["AUC"][0]) <= 0.00011

    formal = load("results/it2_formal.json")
    reference = load("results/risk_coverage_5seed.json")
    assert formal["centroid"]["AUC"] == reference["full_auc"]["cent"]
    for abstain in [0, 10, 20, 30, 40, 50]:
        coverage = 1 - abstain / 100
        actual = formal["risk_coverage"][str(abstain)]
        expected = reference["risk_coverage"][str(coverage)]["U"]
        assert actual["coverage"][0] == coverage
        assert actual["retained_AUC"] == expected
    assert formal["spearman_U_err_pooled"] == 0.0977

    stability = load("results/rule_stability.json")
    assert abs(stability["mean_offdiag"] - 0.620) < 1e-12
    fractions = [v["frac"] for v in stability["fraud_rule_profiles"].values()]
    assert min(fractions) == 0.797 and max(fractions) == 0.905

    sweep = load("results/rule_sweep.json")
    assert [r["R_cap"] for r in sweep] == [50, 100, 200, 500, 1000, 2000, 4000]

    mechanism = load("results/relation_mechanism.json")
    assert mechanism["spearman_excess_homophily_vs_delta_auc"] == 0.5218
    expected_mechanism = [
        ("YelpChi", "RUR", 0.2443, 0.0675),
        ("YelpChi", "RTR", 0.0079, 0.0),
        ("YelpChi", "RSR", 0.0207, 0.0018),
        ("FraudAmazon", "UPU", -0.061, 0.0),
        ("FraudAmazon", "USU", 0.0852, -0.0013),
        ("FraudAmazon", "UVU", 0.0976, 0.0017),
    ]
    actual_mechanism = [
        (r["dataset"], r["graph"], r["excess_homophily"], r["delta_auc"])
        for r in mechanism["rows"]
    ]
    assert actual_mechanism == expected_mechanism, actual_mechanism

    sparse_expected = {
        "yelp": {
            "selected": [{"C": 1.0, "gamma": 0.0} for _ in SEEDS],
            "fallback": [False] * 5,
            "n_candidates": 17,
            "auc": [0.834732, 0.004408],
            "material": [8.8, 1.83303],
            "effective": [424.2, 8.704022],
        },
        "amazon": {
            "selected": [
                {"C": 0.3, "gamma": 0.0}, {"C": 1.0, "gamma": 0.0},
                {"C": 0.1, "gamma": 0.0}, {"C": 0.3, "gamma": 0.0},
                {"C": 0.3, "gamma": 0.5},
            ],
            "fallback": [False, False, False, True, False],
            "n_candidates": 18,
            "auc": [0.964974, 0.003721],
            "material": [5.0, 1.414214],
            "effective": [57.8, 17.022338],
        },
    }
    sparse_docs = {}
    for name, expected in sparse_expected.items():
        doc = load(f"results/audit_sparse_{name}.json")
        sparse_docs[name] = doc
        assert doc["selected"] == expected["selected"]
        assert doc["fallback"] == expected["fallback"]
        assert doc["table"]["sparse"]["test"]["AUC"] == expected["auc"]
        assert doc["table"]["sparse"]["test_alert"]["material_median"] == expected["material"]
        assert doc["table"]["sparse"]["n_effective"] == expected["effective"]
        assert doc["effective_signature_stability"]["sparse"] == [0.0, 0.0]
        for seed in SEEDS:
            per_seed = load(f"results/audit_sparse_{name}_seed{seed}.json")
            assert len(per_seed["candidates"]) == expected["n_candidates"]
            assert per_seed["selected"] in expected["selected"]
    assert "runtime_only_exclusion_fixed_before_complete_test_evaluation" in sparse_docs["yelp"]["protocol"]

    controls = load("results/audit_controls.json")
    control_expected = {
        "YelpChi": ("yelp", [{"C": 0.01} for _ in SEEDS],
                    [0.839374, 0.002052], [12.0, 0.0], [13.0, 0.632456],
                    [0.000063, 0.002672], [-33.560612, -24.039388]),
        "FraudAmazon": ("amazon", [{"C": 0.1}] + [{"C": 0.03} for _ in SEEDS[1:]],
                        [0.968587, 0.004893], [8.4, 1.854724], [8.6, 2.244994],
                        [-0.009218, 0.001383], [-45.898949, -27.701051]),
    }
    for dataset, (name, selected, auc, material, nonzero,
                  auc_ci, material_ci) in control_expected.items():
        doc = controls["datasets"][dataset]
        assert doc["L1LR_selected"] == selected
        assert doc["L1LR_fallback"] == [False] * 5
        assert doc["L1LR_table"]["sparse"]["test"]["AUC"] == auc
        assert doc["L1LR_table"]["sparse"]["test_alert"]["material_median"] == material
        assert doc["L1LR_table"]["sparse"]["n_nonzero"] == nonzero
        intervals = doc["paired_intervals"]["FIS_sparse_minus_dense"]
        assert intervals["AUC"]["ci95"] == auc_ci
        assert intervals["material_median"]["ci95"] == material_ci
        l1_runs = [load(f"results/audit_l1lr_{name}_seed{seed}.json") for seed in SEEDS]
        for per_seed in l1_runs:
            assert len(per_seed["candidates"]) == 6
            assert per_seed["selected"] in selected
            assert per_seed["protocol"]["status"] == "validation_only_selection"
        recomputed_auc = np.array([r["sparse"]["test"]["AUC"] for r in l1_runs])
        assert [round(float(recomputed_auc.mean()), 6),
                round(float(recomputed_auc.std()), 6)] == auc
        fis_runs = [load(f"results/audit_sparse_{name}_seed{seed}.json") for seed in SEEDS]
        for metric, expected_ci in [("AUC", auc_ci), ("material_median", material_ci)]:
            block = "test" if metric == "AUC" else "test_alert"
            deltas = np.array([r["sparse"][block][metric] - r["dense"][block][metric]
                               for r in fis_runs])
            half = 2.7764451051977987 * deltas.std(ddof=1) / np.sqrt(len(deltas))
            recomputed_ci = [round(float(deltas.mean() - half), 6),
                             round(float(deltas.mean() + half), 6)]
            assert recomputed_ci == expected_ci, (dataset, metric, recomputed_ci)

    for seed in SEEDS:
        per_seed = load(f"results/it2f_amazon_seed{seed}.json")
        scores = np.load(ROOT / f"results/scores_5seed/amazon_fis_seed{seed}.npz")
        yte, cent, width = scores["yte"], scores["cent"], scores["U"]
        orders = {
            "risk_coverage": np.argsort(width, kind="mergesort"),
            "risk_coverage_margin": np.argsort(-np.abs(cent - 0.5), kind="mergesort"),
        }
        for key, order in orders.items():
            for abstain in [0, 10, 20, 30, 40, 50]:
                n_keep = int(round((1 - abstain / 100) * len(yte)))
                kept = np.zeros(len(yte), dtype=bool)
                kept[order[:n_keep]] = True
                expected = [round(float(kept.mean()), 4),
                            round(roc_auc_score(yte[kept], cent[kept]), 4)]
                assert per_seed[key][str(abstain)] == expected
    assert envelope["risk_coverage_margin"]["50"]["retained_AUC"] == [0.984, 0.0091]

    print(json.dumps({
        "status": "ok",
        "rule_rows": len(rows),
        "rule_fields": fields,
        "top10_reconstructed": True,
        "amazon_configs_match": True,
        "amazon_full_auc": envelope["centroid"]["AUC"][0],
        "amazon_50pct_auc": envelope["risk_coverage"]["50"]["retained_AUC"][0],
        "stability_range": [min(fractions), max(fractions)],
        "capacity_points": len(sweep),
        "relation_graphs": len(actual_mechanism),
        "relation_spearman": mechanism[
            "spearman_excess_homophily_vs_delta_auc"],
        "sparse_yelp_material_median": sparse_docs["yelp"]["table"]["sparse"]["test_alert"]["material_median"][0],
        "sparse_amazon_material_median": sparse_docs["amazon"]["table"]["sparse"]["test_alert"]["material_median"][0],
        "l1lr_yelp_auc": controls["datasets"]["YelpChi"]["L1LR_table"]["sparse"]["test"]["AUC"],
        "l1lr_amazon_auc": controls["datasets"]["FraudAmazon"]["L1LR_table"]["sparse"]["test"]["AUC"],
        "paired_intervals_checked": True,
        "amazon_margin_50pct_auc": envelope["risk_coverage_margin"]["50"]["retained_AUC"][0],
        "amazon_margin_recomputed_all_seeds": True,
    }, indent=2))


if __name__ == "__main__":
    main()
