# -*- coding: utf-8 -*-
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

OUT = os.path.join(core.ROOT, "..", "submission_asoc_v2", "manuscript_revision",
                   "results", "fig_decomp_revision.pdf")


def main(dataset="yelp", seed=42):
    ds = core.load_dataset(dataset)
    base = os.path.join(core.ROOT, "results", "revision", dataset, "random")
    j = json.load(open(os.path.join(base, f"seed{seed}.json")))
    z = np.load(os.path.join(base, f"seed{seed}.npz"), allow_pickle=True)
    pr = core.prepare(ds, seed, disjoint=False)
    centers, sigmas = core.fit_mfs(pr.Vtr, seed=seed)
    R = int(j["dense"]["selected"]["R_cap"])
    rb = core.build_rule_base(pr.Vtr, pr.ytr, centers, sigmas, R_cap=R)
    Ate = core.activations(pr.Vte, rb)
    typical_A = core.activations(np.median(pr.Vtr, axis=0).reshape(1, -1), rb)[0]
    cases = json.load(open(os.path.join(base, f"cases_seed{seed}.json")))["cases"]
    rows = [cases["typical"]["test_row"], cases["borderline"]["test_row"]]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharey=True)
    labels = ["K1", "K2", "K3", "K4", "K5", "N1", "N2", "N3", "ref", "res"]
    for col, head in enumerate(["dense", "sparse"]):
        w = z[f"{head}_w"]; w0 = float(z[f"{head}_w0"])
        p = core.predict(Ate, w, w0)
        contrib = (Ate - typical_A[None, :]) * w
        for row_i, row in enumerate(rows):
            ax = axes[row_i, col]
            idx = np.where(pr.te == row)[0]
            if len(idx) == 0:
                continue
            ii = idx[0]
            vals = contrib[ii]
            pos = np.sort(vals)[-5:][::-1]
            neg = np.sort(vals)[:3]
            ref = w0 + float(np.dot(typical_A, w))
            residual = (w0 + Ate[ii] @ w) - ref - pos.sum() - neg.sum()
            bar = list(pos) + list(neg) + [ref, residual]
            colors = ["#2b7bba"] * 5 + ["#c0392b"] * 3 + ["#7f7f7f", "#999999"]
            ax.barh(np.arange(len(bar)), bar, color=colors)
            ax.set_yticks(np.arange(len(bar)))
            ax.set_yticklabels(labels)
            ax.invert_yaxis()
            ax.axvline(0, color="black", lw=0.6)
            row_label = "typical" if row_i == 0 else "borderline"
            head_label = "Dense" if head == "dense" else "Sparse"
            ax.set_title(f"{head_label} head — {row_label} (p={p[ii]:.3f})",
                         fontsize=10)
            if row_i == 1:
                ax.set_xlabel("logit contribution")
            if col == 0:
                ax.set_ylabel(row_label.capitalize(), fontsize=10)
    fig.suptitle("Typical-profile decomposition (YelpChi, seed 42)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    print("saved", OUT)


if __name__ == "__main__":
    main()
