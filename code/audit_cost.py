# -*- coding: utf-8 -*-
"""Cross-representation audit cost on YelpChi.

Builds the table used in Section 5.10 of the manuscript. All numbers come
from released artifacts; no model is refitted and no test set is touched.

Outputs: results/audit_cost.json

Usage: python code/audit_cost.py
"""
import csv
import json
import os
import statistics

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def load(path):
    with open(os.path.join(ROOT, path)) as f:
        return json.load(f)


def rule_signatures():
    """Map the seed-42 k16 rule base to its compact feature:term signatures."""
    interp = load("results/interpretability.json")
    feats = interp["k16_features"]
    keep = np.load(os.path.join(RES, "scores_5seed", "fis_seed42.npz"))["keep"]
    fidx = {name: int(keep[i]) for i, name in enumerate(feats)}

    rows = list(csv.DictReader(open(os.path.join(ROOT, "rules", "fis_rules.csv"))))
    by_sig = {}
    for row in rows:
        full = row["rule_full"].strip()
        if full.startswith("IF "):
            full = full[3:]
        full = full.split(" THEN ")[0]
        parts = [p.strip() for p in full.split(" AND ")]
        out = []
        for part in parts:
            name, level = part.rsplit(" is ", 1)
            out.append((fidx[name.strip()],
                        {"low": 0, "mid": 1, "high": 2}[level.strip()]))
        by_sig[";".join(f"{i}:{t}" for i, t in out)] = row
    return by_sig


def atypical_terms(row):
    return len([x for x in row["rule_atypical"].split(" AND ") if x.strip()])


def main():
    sig = rule_signatures()
    sparse_doc = load("results/audit_sparse_yelp_seed42.json")

    effective = {}
    for key in ["dense_signatures", "sparse_signatures"]:
        matched = [sig[s] for s in sparse_doc[key] if s in sig]
        assert len(matched) == len(sparse_doc[key]), (key, len(matched))
        counts = [atypical_terms(r) for r in matched]
        effective[key] = {
            "n_rules": len(matched),
            "atypical_mean": round(statistics.mean(counts), 4),
            "atypical_median": statistics.median(counts),
        }

    agg = load("results/audit_sparse_yelp.json")["table"]
    dense = agg["dense"]["test_alert"]
    sparse = agg["sparse"]["test_alert"]
    controls = load("results/audit_controls.json")["datasets"]["YelpChi"]
    l1lr = controls["L1LR_table"]["sparse"]
    interp = load("results/interp_baselines.json")

    def terms_per_alert(rows, mean_terms):
        return round(rows * mean_terms, 1)

    table = {
        "DT": {
            "unit": "root-to-leaf path",
            "units_per_alert": 1,
            "terms_per_unit": "<= depth",
            "depth_range": [min(interp["DT_depth"]), max(interp["DT_depth"])],
            "terms_per_alert": "<= depth",
            "top8_mass": None,
            "residual": None,
            "global_base": "1 tree",
        },
        "L1LR": {
            "unit": "feature term",
            "units_per_alert": l1lr["test_alert"]["material_median"][0],
            "terms_per_unit": 1.0,
            "terms_per_alert": l1lr["test_alert"]["material_median"][0],
            "top8_mass": l1lr["test_alert"]["top8_mass_median"][0],
            "residual": l1lr["test_alert"]["residual_median"][0],
            "global_base": l1lr["n_effective"][0],
        },
        "FIS_dense": {
            "unit": "rule",
            "units_per_alert": dense["material_median"][0],
            "terms_per_unit": effective["dense_signatures"]["atypical_mean"],
            "terms_per_alert": terms_per_alert(
                dense["material_median"][0],
                effective["dense_signatures"]["atypical_mean"]),
            "top8_mass": dense["top8_mass_median"][0],
            "residual": dense["residual_median"][0],
            "global_base": agg["dense"]["n_effective"][0],
        },
        "FIS_sparse": {
            "unit": "rule",
            "units_per_alert": sparse["material_median"][0],
            "terms_per_unit": effective["sparse_signatures"]["atypical_mean"],
            "terms_per_alert": terms_per_alert(
                sparse["material_median"][0],
                effective["sparse_signatures"]["atypical_mean"]),
            "top8_mass": sparse["top8_mass_median"][0],
            "residual": sparse["residual_median"][0],
            "global_base": agg["sparse"]["n_effective"][0],
        },
    }

    out = {
        "dataset": "YelpChi",
        "protocol": (
            "five-seed medians for units per alert; rule-length statistics "
            "from the seed-42 configuration; terms per alert = material "
            "units x mean atypical terms per effective rule; DT depth from "
            "the validation-selected tree"),
        "effective_rules": effective,
        "rows": table,
    }
    with open(os.path.join(RES, "audit_cost.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
