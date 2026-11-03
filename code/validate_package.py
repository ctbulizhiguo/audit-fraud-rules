# -*- coding: utf-8 -*-
"""Validate the released assets without downloading the raw benchmarks."""
import csv
import json
from pathlib import Path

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

    amazon = load("results/amazon_main_table.json")
    envelope = load("results/it2_amazon.json")
    assert amazon["tuned"] == envelope["tuned"]
    for seed, tuned in zip(SEEDS, amazon["tuned"]):
        per_seed = load(f"results/it2f_amazon_seed{seed}.json")
        assert per_seed["tuned"] == tuned
    assert abs(amazon["table"]["IT2-FIS"]["AUC"][0]
               - envelope["centroid"]["AUC"][0]) <= 0.00011

    stability = load("results/rule_stability.json")
    assert abs(stability["mean_offdiag"] - 0.620) < 1e-12
    fractions = [v["frac"] for v in stability["fraud_rule_profiles"].values()]
    assert min(fractions) == 0.797 and max(fractions) == 0.905

    sweep = load("results/rule_sweep.json")
    assert [r["R_cap"] for r in sweep] == [50, 100, 200, 500, 1000, 2000, 4000]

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
    }, indent=2))


if __name__ == "__main__":
    main()
