# -*- coding: utf-8 -*-
"""Reproduce the YelpChi envelope results from the released five-seed scores.

The script reads results/scores_5seed/fis_seed*.npz, retains exact sample
counts after sorting by envelope width, and writes per-seed and merged JSON
files. It deliberately uses the same released scores as the manuscript tables
instead of retraining a second, numerically different envelope.

Usage: python code/it2_formal.py
Legacy compatibility: python code/it2_formal.py merge
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SCORE_DIR = ROOT / "results" / "scores_5seed"
RESULT_DIR = ROOT / "results"
SEEDS = [42, 7, 123, 2024, 555]
ABST = [0, 10, 20, 30, 40, 50]


def metrics(y, p):
    pred = (p > 0.5).astype(int)
    return [
        float(roc_auc_score(y, p)),
        float(f1_score(y, pred, average="macro")),
        float(np.sqrt(
            recall_score(y, pred, pos_label=1)
            * recall_score(y, pred, pos_label=0)
        )),
    ]


def rounded(values, digits=4):
    if isinstance(values, np.ndarray):
        values = values.tolist()
    if isinstance(values, dict):
        return {key: rounded(value, digits) for key, value in values.items()}
    if isinstance(values, (list, tuple)):
        return [rounded(v, digits) for v in values]
    return round(float(values), digits)


def run_seed(seed):
    path = SCORE_DIR / f"fis_seed{seed}.npz"
    if not path.is_file():
        raise SystemExit(
            f"Missing {path}. Run python code/run_5seed_scores.py first."
        )
    with np.load(path) as scores:
        y = scores["yte"].astype(int)
        cent = scores["cent"].astype(float)
        U = scores["U"].astype(float)

    coverage = {}
    order = np.argsort(U, kind="mergesort")
    for u in ABST:
        n_keep = int(round((1 - u / 100) * len(U)))
        kept = order[:n_keep]
        coverage[str(u)] = [
            float(n_keep / len(U)),
            float(roc_auc_score(y[kept], cent[kept])),
        ]

    err = ((cent > 0.5).astype(int) != y).astype(float)
    return {
        "seed": seed,
        "centroid": metrics(y, cent),
        "risk_coverage": coverage,
        "spearman_U_err": float(spearmanr(U, err)[0]),
        "mean_U": float(U.mean()),
        "_y": y,
        "_err": err,
        "_U": U,
    }


def public_run(run):
    return {
        key: rounded(value) if key != "seed" else value
        for key, value in run.items()
        if not key.startswith("_")
    }


def merge(runs):
    cent = np.asarray([run["centroid"] for run in runs])
    rc = {}
    for u in ABST:
        arr = np.asarray([
            run["risk_coverage"][str(u)] for run in runs
        ])
        # Preserve the historical [mean, std] schema for both fields.
        rc[str(u)] = {
            "coverage": [rounded(arr[:, 0].mean()), rounded(arr[:, 0].std())],
            "retained_AUC": [rounded(arr[:, 1].mean()), rounded(arr[:, 1].std())],
        }

    rho = np.asarray([run["spearman_U_err"] for run in runs])
    pooled_rho = float(spearmanr(
        np.concatenate([run["_U"] for run in runs]),
        np.concatenate([run["_err"] for run in runs]),
    )[0])
    mean_U = np.asarray([run["mean_U"] for run in runs])
    return {
        "protocol": (
            "released five-seed per-sample scores; envelope = primary + 5 fold "
            "replicas; exact retained counts by stable sorting of U"
        ),
        "source_scores": [f"fis_seed{seed}.npz" for seed in SEEDS],
        "seeds": SEEDS,
        "centroid": {
            "AUC": rounded([cent[:, 0].mean(), cent[:, 0].std()]),
            "F1_macro": rounded([cent[:, 1].mean(), cent[:, 1].std()]),
            "G_mean": rounded([cent[:, 2].mean(), cent[:, 2].std()]),
        },
        "risk_coverage": rc,
        "spearman_U_err": rounded([rho.mean(), rho.std()]),
        "spearman_U_err_pooled": rounded(pooled_rho),
        "spearman_U_err_note": (
            "spearman_U_err is the per-seed mean and population standard "
            "deviation; spearman_U_err_pooled pools all five test sets and "
            "is the value reported in the manuscript"
        ),
        "mean_U": rounded([mean_U.mean(), mean_U.std()]),
    }


def main():
    if len(sys.argv) > 2 or (len(sys.argv) == 2 and sys.argv[1] != "merge"):
        raise SystemExit(
            "Usage: python code/it2_formal.py [merge]. Per-seed retraining "
            "has been replaced by aggregation of the released score files."
        )

    runs = [run_seed(seed) for seed in SEEDS]
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    for run in runs:
        path = RESULT_DIR / f"it2f_seed{run['seed']}.json"
        with path.open("w", encoding="utf-8") as f:
            json.dump(public_run(run), f, indent=2, ensure_ascii=False)

    merged = merge(runs)
    out = RESULT_DIR / "it2_formal.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)

    print(
        f"IT2 centroid AUC {merged['centroid']['AUC'][0]:.4f}"
        f"±{merged['centroid']['AUC'][1]:.4f}"
    )
    for u in ABST:
        values = merged["risk_coverage"][str(u)]
        print(
            f"abstain {u:2d}%: coverage {values['coverage'][0]:.3f}  "
            f"retained AUC {values['retained_AUC'][0]:.4f}"
            f"±{values['retained_AUC'][1]:.4f}"
        )
    print(
        f"Spearman(U,err) per-seed {merged['spearman_U_err'][0]:.4f}"
        f"±{merged['spearman_U_err'][1]:.4f}; "
        f"pooled {merged['spearman_U_err_pooled']:.4f}"
    )
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
