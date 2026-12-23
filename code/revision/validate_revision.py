# -*- coding: utf-8 -*-
"""Validate the frozen revision-p0 assets offline (no refitting by default).

Run from the replication root (offline, takes a few seconds):
    python code/revision/validate_revision.py

Optional deep check (requires the exact manifest environment and shell-pinned
threads BEFORE Python starts; rebuilds membership functions in memory only and
never writes to results/):
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 OMP_DYNAMIC=FALSE \
    python code/revision/validate_revision.py --refit --refit-seeds 42

Add --check-env to also assert that the current interpreter's package versions
match results/revision/manifest.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "revision"
SEEDS = [42, 7, 123, 2024, 555]
SETTINGS = [("yelp", "random"), ("yelp", "user_disjoint"), ("amazon", "random")]


def load_json(p: Path):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def approx(a, b, tol=1e-6, msg=""):
    if abs(float(a) - float(b)) > tol:
        raise AssertionError(f"{msg or 'value'} mismatch: {a} vs {b}")


def check_offline() -> dict:
    manifest = load_json(RESULTS / "manifest.json")
    tp = manifest.get("thread_pinning", {})
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        assert tp.get(key) == "1", f"manifest thread_pinning missing {key}=1"

    # Lock file consistency with manifest versions (root requirements.txt).
    req_path = ROOT / "requirements.txt"
    req_text = req_path.read_text(encoding="utf-8") if req_path.exists() else ""
    for pkg, key in (("numpy", "numpy"), ("scipy", "scipy"),
                     ("scikit-learn", "sklearn")):
        pin = f"{pkg}=={manifest[key]}"
        assert pin in req_text, f"{req_path.name} does not contain {pin}"

    required_scripts = [
        "core.py", "run_fis.py", "run_l1.py", "ablation_revision.py",
        "aggregate.py", "operating_point.py", "rule_audit.py", "stability.py",
        "top20_stability.py", "strict_product.py", "selection_sensitivity.py",
        "threshold_sensitivity.py", "selection_ablation.py",
        "margin_abstention.py", "case_audit.py", "make_case_figure.py",
        "run_amazon_baselines.py", "check_kmeans_thread_sensitivity.py",
    ]
    for s in required_scripts:
        assert (ROOT / "code" / "revision" / s).is_file(), f"missing script {s}"

    # Native-run convergence audit and independent refit verification files.
    ca_path = RESULTS / "convergence_audit.json"
    assert ca_path.is_file(), "missing results/revision/convergence_audit.json"
    ca = load_json(ca_path)["summary"]
    assert ca["n_total_candidates"] == 270
    assert ca["n_converged"] + ca["n_nonconverged"] == 270
    ca_doc = load_json(ca_path)
    assert len(ca_doc["candidates"]) == 270
    if ca["all_converged"]:
        assert ca["n_nonconverged"] == 0
        assert all(r["converged"] is True for r in ca_doc["candidates"])

    rv_path = RESULTS / "reproducibility_verification.json"
    assert rv_path.is_file(), "missing results/revision/reproducibility_verification.json"
    rv = load_json(rv_path)["summary"]
    assert rv["n_seed_settings_checked"] == 15
    assert rv.get("all_selected_sparse_configs_match", True) is True
    # Clean-environment baseline lock check (informational file presence + pin consistency)
    breq = ROOT / "requirements-amazon-baselines.txt"
    assert breq.is_file() and "interpret-core==0.7.8" in breq.read_text()

    n_checks = 0
    for ds, sp in SETTINGS:
        d = RESULTS / ds / sp
        assert (d / "summary.json").is_file(), f"missing summary in {d}"
        summary = load_json(d / "summary.json")
        op = load_json(d / "operating_point.json")["points"]
        sa = load_json(d / "selection_ablation.json")["per_seed"]
        ma = load_json(d / "margin_abstention.json")["models"]
        ss = load_json(d / "selection_sensitivity.json")
        ts = load_json(d / "threshold_sensitivity.json")

        mats_typ = {"dense": [], "sparse": []}
        aucs = {"dense": [], "sparse": []}
        aps = {"dense": [], "sparse": []}

        for i, sd in enumerate(SEEDS):
            j = load_json(d / f"seed{sd}.json")
            z = np.load(d / f"seed{sd}.npz")
            y = z["yte"]
            sa_meta = j.get("split_audit", {})
            assert len(y) == int(sa_meta["n_test"]), "split_audit n_test vs yte length"
            if ds == "amazon":
                assert int(sa_meta["n_train"]) + int(sa_meta["n_val"]) + int(sa_meta["n_test"]) == 8639, \
                    "Amazon split must cover only the 8,639 official labeled nodes"
                # On Amazon the labeled pool (indices >= 3305) has 648-705 non-empty cells (<1000),
                # so R_cap=1000 and R_cap=2000 build the identical rule base and tie on val AUC.
                vc = {(int(c["R_cap"]), float(c["C"])): float(c["val"]["AUC"])
                      for c in j["dense"]["candidates"]}
                for cc in (0.1, 0.3, 1.0):
                    approx(vc[(1000, cc)], vc[(2000, cc)], 1e-15, "Amazon R=1000 vs R=2000 tie")
            r_cap = int(j["dense"]["selected"]["R_cap"])
            actual_cols = int(j["rule_base"]["n_rules"])
            expected_len = min(r_cap, actual_cols)
            assert z["dense_w"].shape == (expected_len,), (ds, sp, sd, "dense_w len")
            assert z["sparse_w"].shape == (expected_len,), (ds, sp, sd, "sparse_w len")

            # All 18 (C, gamma) candidates present with val metrics and C/gamma grid.
            cands = j["sparse"]["candidates"]
            pairs = {(float(c["C"]), float(c["gamma"])) for c in cands if "val" in c}
            assert len(pairs) == 18, f"{ds} {sp} seed {sd}: expected 18 valid candidates, got {len(pairs)}"
            assert (1.0, 1.0) in pairs, f"gamma=1,C=1 missing in {ds} {sp} seed {sd}"

            # Selected sparse weights must equal one of the stored candidate rows.
            c_c = z["candidate_C"].astype(float)
            c_g = z["candidate_gamma"].astype(float)
            sel_c = float(j["sparse"]["selected"]["C"])
            sel_g = float(j["sparse"]["selected"]["gamma"])
            hits = np.where((c_c == sel_c) & (c_g == sel_g))[0]
            assert len(hits) == 1, f"selected (C,gamma) not unique in candidate_C/gamma"
            approx(np.max(np.abs(z["candidate_W"][hits[0]] - z["sparse_w"])), 0.0, 1e-12,
                   "selected sparse_w vs candidate_W row")

            # Recorded convergence fields (if present) must be internally consistent.
            for c in cands:
                if "solver_fit" in c:
                    sf = c["solver_fit"]
                    expected_flag = (len(sf["convergence_warnings"]) == 0
                                     and sf["n_iter"] < sf["max_iter"])
                    assert sf["converged"] == expected_flag, "solver_fit converged flag inconsistent"
            if j["sparse"].get("all_candidates_converged") is True:
                assert all(c.get("solver_fit", {}).get("converged") is True for c in cands), \
                    "all_candidates_converged=True but a candidate did not converge"

            for model in ("dense", "sparse"):
                p = z[f"p_{model}_test"]
                auc = roc_auc_score(y, p)
                ap = average_precision_score(y, p)
                approx(auc, j[model]["test"]["AUC"], 1e-12, f"{ds} {sp} {sd} {model} AUC")
                approx(ap, j[model]["test"]["AP"], 1e-12, f"{ds} {sp} {sd} {model} AP")
                pred = p > 0.5
                assert int(pred.sum()) == int(j[model]["test"]["n_alerts"]), "n_alerts mismatch"
                # Cross-check with operating_point.json per-seed record
                r0 = op[model]["score_0.5"][i]
                assert r0["n_alerts"] == int(pred.sum()), "operating_point n_alerts mismatch"
                approx(round(float(y[pred].mean()), 4), r0["precision"], 1e-9, "op precision")

                aucs[model].append(auc)
                aps[model].append(ap)
                mats_typ[model].append(j[model]["burden"]["primary"]["material_median"])
                if model == "sparse":
                    mkey = "FIS_sparse"
                    approx(ma[mkey][i]["1.0"], j["sparse"]["test"]["AUC"], 1e-9, "margin full AUC")

            # Selection ablation protocol row must match frozen selected head.
            sar = sa[str(sd)]["protocol"]
            approx(sar["AUC"], j["sparse"]["test"]["AUC"], 1e-9, "selabl protocol AUC")
            approx(sar["AP"], j["sparse"]["test"]["AP"], 1e-9, "selabl protocol AP")

            # L1 control NPZ vs JSON.
            lz = np.load(d / f"l1_seed{sd}.npz")
            lj = load_json(d / f"l1_seed{sd}.json")
            approx(roc_auc_score(lz["yte"], lz["p_sparse_test"]), lj["sparse"]["test"]["AUC"], 1e-12, "L1 AUC")
            approx(average_precision_score(lz["yte"], lz["p_sparse_test"]), lj["sparse"]["test"]["AP"], 1e-12, "L1 AP")
            n_checks += 1

        # Summary.json aggregate means match per-seed means (summary rounds to 6 decimals).
        for model in ("dense", "sparse"):
            approx(np.mean(aucs[model]), summary[model]["AUC"][0], 2e-6, "summary AUC mean")
            approx(np.mean(aps[model]), summary[model]["AP"][0], 2e-6, "summary AP mean")
            approx(np.mean(mats_typ[model]), summary[model]["material_typical"][0], 2e-6, "summary material mean")

        # Selection sensitivity internal totals and Table-9-style reconciliation.
        assert ss["totals"]["n"] == 45
        rec_sum = sum(v["recovered"] for v in ss["per_seed"].values())
        fb_sum = sum(v["fallback"] for v in ss["per_seed"].values())
        assert rec_sum == ss["totals"]["recovered"] and fb_sum == ss["totals"]["fallback"]

        # Stability common-feature count derived independently from feature names.
        name_sets = [set(load_json(d / f"seed{sd}.json")["features"]["names"]) for sd in SEEDS]
        common_n = len(set.intersection(*name_sets))
        st = load_json(d / "stability.json")
        assert st["n_common_features"] == common_n, "stability common feature count mismatch"

        # Random-split extras (strict product present only for random split).
        for sd in SEEDS:
            ab = load_json(d / f"ablation_seed{sd}.json")
            approx(ab["full"]["AUC"], load_json(d / f"seed{sd}.json")["dense"]["test"]["AUC"], 1e-12)
            if sp == "random":
                load_json(d / f"strict_product_seed{sd}.json")

        # Rule audit alert-mask consistency (rule_audit.py stores both test-all and test-alert fields).
        ra42 = load_json(d / "rule_audit_dense_seed42.json") if (d / "rule_audit_dense_seed42.json").is_file() else None
        if ra42 and "n_test_alerts" in ra42:
            z42 = np.load(d / "seed42.npz")
            assert ra42["n_test_alerts"] == int((z42["p_dense_test"] > 0.5).sum()), "rule_audit n_test_alerts"
            for r in ra42["top10_by_importance"]:
                assert "median_terms_satisfied_alerts" in r
                assert 0.0 <= r["median_terms_satisfied_alerts"] <= 16.0
                assert 0.0 <= r["mean_terms_satisfied_alerts"] <= 16.0

        # Amazon matched labeled-split baselines: JSON metrics must equal metrics from saved NPZ scores.
        if ds == "amazon" and sp == "random":
            bsum = load_json(d / "baselines_labeled_summary.json")
            b_means = {m: [] for m in bsum["models"]}
            for sd in SEEDS:
                bj = load_json(d / f"baselines_labeled_seed{sd}.json")
                bz = np.load(d / f"baselines_labeled_seed{sd}.npz")
                approx(len(bz["yte"]), 3456, 0, "amazon baseline test size")
                assert np.array_equal(bz["yte"], np.load(d / f"seed{sd}.npz")["yte"]), "baseline yte differs from FIS yte"
                for mname, mv in bj["models"].items():
                    p = bz[f"p_{mname}"]
                    approx(roc_auc_score(bz["yte"], p), mv["AUC"], 1e-12, f"baseline AUC {mname}")
                    approx(average_precision_score(bz["yte"], p), mv["AP"], 1e-12, f"baseline AP {mname}")
                    b_means[mname].append(mv["AUC"])
            for mname in b_means:
                approx(np.mean(b_means[mname]), bsum["models"][mname]["AUC"][0], 2e-6, "baseline summary AUC")

    return {"status": "ok", "seed_files_checked": n_checks, "settings_checked": len(SETTINGS),
            "offline_checks": "all passed"}


def check_refit(seeds_to_run, strict_env: bool) -> dict:
    # Import core only after callers have set thread env vars; also enforce via threadpoolctl.
    from threadpoolctl import threadpool_limits
    import sys
    sys.path.insert(0, str(ROOT / "code"))
    with threadpool_limits(limits=1):
        from revision import core
        manifest = load_json(RESULTS / "manifest.json")
        if strict_env:
            import sklearn, scipy
            cur = {"python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
                   "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__}
            for k in ("python", "numpy", "scipy", "sklearn"):
                if cur[k] != manifest[k]:
                    raise AssertionError(f"--refit requires {k}=={manifest[k]} (got {cur[k]}); use the pinned environment")

        results = []
        for ds, sp in SETTINGS:
            ds_obj = core.load_dataset(ds)
            for sd in seeds_to_run:
                j = load_json(RESULTS / ds / sp / f"seed{sd}.json")
                z = np.load(RESULTS / ds / sp / f"seed{sd}.npz")
                pr = core.prepare(ds_obj, sd, disjoint=(sp == "user_disjoint"))
                centers, sigmas = core.fit_mfs(pr.Vtr, seed=sd)
                rb = core.build_rule_base(pr.Vtr, pr.ytr, centers, sigmas, R_cap=2000)
                typical_A = core.activations(np.median(pr.Vtr, axis=0).reshape(1, -1), rb)[0][:int(j["dense"]["selected"]["R_cap"])]
                # For Amazon actual columns can be < R_cap; slice to saved typical_A length
                typical_A = typical_A[:len(z["typical_A"])]
                diff = float(np.max(np.abs(typical_A - z["typical_A"])))
                approx(diff, 0.0, 1e-10, f"refit typical_A {ds} {sp} {sd}")
                results.append({"dataset": ds, "split": sp, "seed": sd, "typical_A_max_abs_diff": diff})
        return {"status": "ok", "refit_checks": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", action="store_true", help="rebuild membership functions/activations in memory and compare typical_A")
    ap.add_argument("--refit-seeds", type=int, nargs="+", default=[42], help="seeds for --refit (default: 42)")
    ap.add_argument("--check-env", action="store_true", help="assert runtime package versions equal manifest.json")
    args = ap.parse_args()

    if args.check_env and not args.refit:
        manifest = load_json(RESULTS / "manifest.json")
        import sys, sklearn, scipy
        cur = {"python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
               "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__}
        for k in ("python", "numpy", "scipy", "sklearn"):
            assert cur[k] == manifest[k], f"{k} mismatch: {cur[k]} != {manifest[k]}"

    out = check_offline()
    if args.refit:
        out.update(check_refit(args.refit_seeds, strict_env=True))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
