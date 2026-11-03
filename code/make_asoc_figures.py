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
    d = np.load(os.path.join(OUT, "it2_plot_arrays.npz"))
    y = d["yte"].astype(int)
    p = d["cent"]
    U = d["U"]
    err = d["err"].astype(int)
    margin = np.abs(p - 0.5)

    covs = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    n = len(y)

    def curve(score, sign=-1):
        order = np.argsort(sign * np.asarray(score, float), kind="mergesort")
        out = []
        for c in covs:
            k = int(round(c * n))
            keep = order[:k]
            out.append(_auc(y[keep], p[keep]))
        return out

    auc_u = curve(U, +1)      # keep lowest U
    auc_m = curve(margin, -1)  # keep highest margin

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax = axes[0]
    ax.plot([c * 100 for c in covs], auc_u, "o-", color="#c0504d", label="envelope $U(x)$")
    ax.plot([c * 100 for c in covs], auc_m, "s--", color="#2e6da4", label="margin $|p-0.5|$")
    ax.set_xlabel("coverage (%)")
    ax.set_ylabel("retained-set AUC")
    ax.set_xticks([50, 60, 70, 80, 90, 100])
    ax.set_ylim(0.82, 0.93)
    ax.legend(loc="lower left")
    ax.set_title("(a) selective prediction (YelpChi, seed 42)")

    ax = axes[1]
    bins = np.linspace(0, np.quantile(U, 0.99), 40)
    ax.hist(U[err == 0], bins=bins, density=True, alpha=0.55,
            color="#2e6da4", label="correct")
    ax.hist(U[err == 1], bins=bins, density=True, alpha=0.55,
            color="#c0504d", label="misclassified")
    ax.set_xlabel("envelope width $U(x)$")
    ax.set_ylabel("density")
    ax.legend(loc="upper right")
    ax.set_title("(b) width by correctness")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_risk_coverage_asoc.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig_risk_coverage_asoc.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig_decomp():
    d = json.load(open(os.path.join(OUT, "ins_interpretability.json")))
    cases = [d["cases"][0], d["cases"][2]]
    titles = ["(a) clear fraud alert (posterior 0.996)",
              "(b) borderline case (posterior 0.500)"]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6),
                             gridspec_kw={"width_ratios": [1, 1]})
    for ax, case, title in zip(axes, cases, titles):
        pos = case["top_positive"][:5]
        neg = case["top_negative"][:3]
        entries = ([("K%d" % (i + 1), e["contrib"]) for i, e in enumerate(pos)]
                   + [("N%d" % (i + 1), e["contrib"]) for i, e in enumerate(neg)]
                   + [("bias", case["bias_w0"])])
        shown = sum(v for _, v in entries)
        residual = case["logit"] - shown
        entries.append(("other\nrules", residual))
        labels = [e[0] for e in entries]
        vals = [e[1] for e in entries]
        colors = ["#4878a8" if v > 0 else "#c08050" for v in vals]
        colors[-1] = "#888888"
        ypos = np.arange(len(entries))[::-1]
        ax.barh(ypos, vals, color=colors, height=0.62)
        for yp, v in zip(ypos, vals):
            ax.text(v + (0.05 if v >= 0 else -0.05), yp, f"{v:+.2f}",
                    va="center", ha="left" if v >= 0 else "right", fontsize=7.5)
        ax.set_yticks(ypos, labels, fontsize=7.5)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("logit contribution")
        ax.set_title(title, fontsize=8)
        ax.set_xlim(min(vals + [0]) - 0.65, max(vals) + 1.0)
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
