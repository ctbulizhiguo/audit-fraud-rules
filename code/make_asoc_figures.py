# -*- coding: utf-8 -*-
"""Generate figures for the ASOC (application-forward) version.

Outputs (results/):
  fig_regime_asoc.pdf        conceptual regime diagram (motivating model)
  fig_risk_coverage_asoc.pdf risk-coverage: envelope vs margin (+ U histogram)
  fig_decomp_asoc.pdf        per-alert decomposition with an "other rules" bar

Usage: python revision/scripts/make_asoc_figures.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

OUT = "results"


def _rankdata(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    ranks = np.empty(len(a))
    i, n = 0, len(a)
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return ranks


def _auc(y, p):
    y = np.asarray(y, int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    r = _rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fig_regime():
    fig, ax = plt.subplots(figsize=(7.0, 1.55))
    d1, d0 = 0.6, 1.4
    ax.axvspan(0, d1, color="#f6c9c9", lw=0)
    ax.axvspan(d1, d0, color="#f8e2b0", lw=0)
    ax.axvspan(d0, 2.4, color="#c9e3c6", lw=0)
    ax.axvline(d1, color="k", lw=0.8, ls="--")
    ax.axvline(d0, color="k", lw=0.8, ls="--")
    ax.text(d1 / 2, 0.55, "Pooling\n(low type brushes)", ha="center", va="center")
    ax.text((d1 + d0) / 2, 0.55, "Defensive separation\n(high type brushes)",
            ha="center", va="center")
    ax.text((d0 + 2.4) / 2, 0.55, "Natural separation\n(no brushing)",
            ha="center", va="center")
    ax.annotate(r"$d_1$", (d1, 0.97), ha="center", va="top",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.annotate(r"$d_0$", (d0, 0.97), ha="center", va="top",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xlim(0, 2.4)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([])
    ax.set_xlabel("governance level $d$")
    for s in ["left", "bottom"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_regime_asoc.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig_regime_asoc.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig_risk_coverage():
    """Five-seed risk-coverage figure used in the manuscript (Fig. 2)."""
    with open(os.path.join(OUT, "risk_coverage_5seed.json")) as f:
        rc = json.load(f)["risk_coverage"]

    covs = ["1.0", "0.9", "0.8", "0.7", "0.6", "0.5"]
    x = [100 * float(c) for c in covs]
    styles = {
        "U": ("envelope $U(x)$", "#c0504d", "o-"),
        "fis_margin": ("FIS margin", "#2e6da4", "s--"),
        "lr_margin": ("LR margin", "#3a8a3a", "^--"),
        "hgb_margin": ("HGB margin", "#d98c1f", "D:"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax = axes[0]
    for key, (label, color, fmt) in styles.items():
        mean = np.array([rc[c][key][0] for c in covs])
        std = np.array([rc[c][key][1] for c in covs])
        ax.plot(x, mean, fmt, color=color, markersize=4, label=label)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12,
                        linewidth=0)
    ax.set_xlabel("coverage (%)")
    ax.set_ylabel("retained-set AUC")
    ax.set_xticks([50, 60, 70, 80, 90, 100])
    ax.set_xlim(48, 102)
    ax.legend(loc="upper right", ncol=2, frameon=True)
    ax.set_title("(a) selective prediction (YelpChi, 5 seeds)")

    # Pooled width distribution over the five released test sets.
    Us, errs = [], []
    for seed in [42, 7, 123, 2024, 555]:
        d = np.load(os.path.join(OUT, "scores_5seed", f"fis_seed{seed}.npz"))
        y = d["yte"].astype(int)
        Us.append(d["U"])
        errs.append(((d["p_fis"] > 0.5).astype(int) != y).astype(int))
    U = np.concatenate(Us)
    err = np.concatenate(errs)

    ax = axes[1]
    bins = np.linspace(0, np.quantile(U, 0.99), 40)
    ax.hist(U[err == 0], bins=bins, density=True, alpha=0.55,
            color="#2e6da4", label="correct")
    ax.hist(U[err == 1], bins=bins, density=True, alpha=0.55,
            color="#c0504d", label="misclassified")
    ax.set_xlabel("envelope width $U(x)$")
    ax.set_ylabel("density")
    ax.legend(loc="upper right")
    ax.set_title("(b) width by correctness (pooled)")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_risk_coverage_asoc.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig_risk_coverage_asoc.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig_decomp():
    with open(os.path.join(OUT, "audit_cases.json"), encoding="utf-8") as f:
        cases = json.load(f)["datasets"]["yelp"]["cases"]

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.3))
    for col, case in enumerate(cases):
        for row, model in enumerate(["dense", "sparse"]):
            ax = axes[row, col]
            block = case[model]
            pos = block["top_positive"][:5]
            neg = block["top_negative"][:3]
            entries = ([(f"K{i + 1}", e["contribution"]) for i, e in enumerate(pos)]
                       + [(f"N{i + 1}", e["contribution"]) for i, e in enumerate(neg)]
                       + [("bias", block["bias"]),
                          ("other\nrules", block["residual"])])
            labels = [e[0] for e in entries]
            vals = [e[1] for e in entries]
            colors = ["#4878a8" if v > 0 else "#c08050" for v in vals]
            colors[-2:] = ["#888888", "#888888"]
            ypos = np.arange(len(entries))[::-1]
            ax.barh(ypos, vals, color=colors, height=0.62)
            for yp, value in zip(ypos, vals):
                ax.text(value + (0.04 if value >= 0 else -0.04), yp, f"{value:+.2f}",
                        va="center", ha="left" if value >= 0 else "right", fontsize=7)
            ax.set_yticks(ypos, labels, fontsize=7.5)
            ax.axvline(0, color="k", lw=0.8)
            if row == 1:
                ax.set_xlabel("logit contribution")
            case_name = "typical" if case["tag"] == "typical_alert" else "borderline"
            ax.set_title(f'{model}: {case_name} alert ($p={block["probability"]:.3f}$)',
                         fontsize=8)
            lo, hi = min(vals + [0]), max(vals)
            span = max(hi - lo, 0.5)
            ax.set_xlim(lo - 0.38 * span, hi + 0.32 * span)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_decomp_asoc.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig_decomp_asoc.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_regime()
    fig_risk_coverage()
    fig_decomp()
    print("saved: fig_regime_asoc.pdf, fig_risk_coverage_asoc.pdf, fig_decomp_asoc.pdf")
