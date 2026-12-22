# -*- coding: utf-8 -*-
"""Aggregate revised per-seed results into manuscript-ready summaries."""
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
from scipy.stats import t as student_t

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from revision import core  # noqa: E402


def ms(vals):
    vals = np.asarray(vals, float)
    return [round(float(vals.mean()), 6), round(float(vals.std()), 6)]


def paired_ci(vals):
    vals = np.asarray(vals, float)
    m = float(vals.mean())
    sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    half = 0.0 if len(vals) < 2 or sd == 0 else float(
        student_t.ppf(0.975, len(vals) - 1) * sd / np.sqrt(len(vals)))
    return [round(m, 6), round(m - half, 6), round(m + half, 6)]


def main(dataset, split):
    d = os.path.join(core.ROOT, "results", "revision", dataset, split)
    seeds = core.SEEDS
    fis = [json.load(open(os.path.join(d, f"seed{s}.json"))) for s in seeds]
    l1path = [os.path.join(d, f"l1_seed{s}.json") for s in seeds]
    l1 = [json.load(open(p)) for p in l1path if os.path.exists(p)]
    out = {"dataset": dataset, "split": split, "seeds": seeds,
           "n_l1": len(l1)}
    rows = []
    for s, r in zip(seeds, fis):
        assert r["seed"] == s
        rows.append(r)
    for model in ("dense", "sparse"):
        def get(block, key):
            return [r[block]["test"][key] for r in rows]
        out[model] = {
            "AUC": ms(get(model, "AUC")),
            "AP": ms(get(model, "AP")),
            "F1_macro": ms(get(model, "F1_macro")),
            "G_mean": ms(get(model, "G_mean")),
            "material_typical": ms([r[model]["burden"]["primary"]["material_median"] for r in rows]),
            "material_raw": ms([r[model]["burden"]["material_median"] for r in rows]),
            "material_mean_centered": ms([r[model]["burden"]["material_median_centered"] for r in rows]),
            "top8_mass_typical": ms([r[model]["burden"]["primary"]["top8_mass_median"] for r in rows]),
            "residual_typical": ms([r[model]["burden"]["primary"]["residual_median"] for r in rows]),
            "direction_top8": ms([r[model]["direction"]["8"]["direction"] for r in rows]),
            "direction_top16": ms([r[model]["direction"]["16"]["direction"] for r in rows]),
            "median_k_to_0.1": ms([r[model]["direction"]["median_k_to_0.1"] for r in rows]),
            "selected_C": [r[model]["selected"]["C"] for r in rows],
            "selected_gamma": [r[model]["selected"].get("gamma") for r in rows],
            "fallback": [r[model].get("fallback") for r in rows],
        }
    if l1:
        out["fis_minus_l1"] = {}
        out["l1_lr_sparse"] = {
            "AUC": ms([r["sparse"]["test"]["AUC"] for r in l1]),
            "AP": ms([r["sparse"]["test"]["AP"] for r in l1]),
            "material_median": ms([r["sparse"]["selected"]["material_median"] for r in l1]),
            "selected_C": [r["sparse"]["selected"]["C"] for r in l1],
        }
        # paired FIS sparse - L1 sparse on matching seeds
        map_l1 = {r["seed"]: r for r in l1}
        paired = []
        for r in fis:
            if r["seed"] in map_l1:
                paired.append({
                    "seed": r["seed"],
                    "dAUC": r["sparse"]["test"]["AUC"] - map_l1[r["seed"]]["sparse"]["test"]["AUC"],
                    "dAP": r["sparse"]["test"]["AP"] - map_l1[r["seed"]]["sparse"]["test"]["AP"],
                    "dMaterial": (r["sparse"]["burden"]["primary"]["material_median"]
                                  - map_l1[r["seed"]]["sparse"]["selected"]["material_median"]),
                })
        out["fis_minus_l1"]["dAUC"] = paired_ci([p["dAUC"] for p in paired])
        out["fis_minus_l1"]["dAP"] = paired_ci([p["dAP"] for p in paired])
        out["fis_minus_l1"]["dMaterial"] = paired_ci([p["dMaterial"] for p in paired])
    # paired sparse-dense
    out["sparse_minus_dense"] = {
        "dAUC": paired_ci([r["sparse"]["test"]["AUC"] - r["dense"]["test"]["AUC"] for r in fis]),
        "dAP": paired_ci([r["sparse"]["test"]["AP"] - r["dense"]["test"]["AP"] for r in fis]),
        "dMaterial_typical": paired_ci([r["sparse"]["burden"]["primary"]["material_median"]
                                        - r["dense"]["burden"]["primary"]["material_median"] for r in fis]),
        "dTop8_typical": paired_ci([r["sparse"]["burden"]["primary"]["top8_mass_median"]
                                    - r["dense"]["burden"]["primary"]["top8_mass_median"] for r in fis]),
    }
    path = os.path.join(d, "summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("saved ->", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["yelp", "amazon"])
    ap.add_argument("split", choices=["random", "user_disjoint"])
    args = ap.parse_args()
    main(args.dataset, args.split)
