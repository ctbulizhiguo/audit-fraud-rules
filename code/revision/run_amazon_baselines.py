# -*- coding: utf-8 -*-
"""Run FraudAmazon baselines on the official labeled-node split (indices 3305..11943).

All models use the exact 40/20/40 train/validation/test indices and k16 columns
produced by code/revision/core.py prepare() under the labeled-node split
(excluding the 3,305 unlabeled placeholder nodes per DGL FraudDataset / GADBench).
Model hyperparameters and algorithms follow the original v1 baseline scripts:
  - LabelProp (homo graph propagation seeded on train only), LR/RF/HGB/MLP on k16
    and HGB on raw25 (code/experiment_amazon.py);
  - DT (depth selected on val AUC), GAM (SplineTransformer + balanced LR),
    EBM0 and EBM (code/interp_baselines_amazon.py);
  - FURIA-inspired rule learner (code/fuzzy_baseline.py FuzzyRuleLearner with
    validation max-G-mean threshold, as in code/fuzzy_baseline_amazon.py);
  - GCN, GraphSAGE (mean), R-GCN on raw 25-dim features (pure PyTorch classes and
    early stopping identical to code/gnn_amazon.py, threads set to 1).

Usage (from repository root, pinned environment with interpret and torch):
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_DYNAMIC=FALSE
    python code/revision/run_amazon_baselines.py <seed>
    python code/revision/run_amazon_baselines.py merge
"""
import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["OMP_DYNAMIC"] = "FALSE"
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from interpret.glassbox import ExplainableBoostingClassifier
import interpret as _interpret_pkg

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code" / "revision"))
sys.path.insert(0, str(ROOT / "code"))
from revision import core  # noqa: E402
import fuzzy_baseline as fb  # noqa: E402

torch.set_num_threads(1)

SEEDS = [42, 7, 123, 2024, 555]
OUT_DIR = ROOT / "results" / "revision" / "amazon" / "random"


def metr(yt, p, thr=0.5):
    yt = np.asarray(yt)
    pred = (np.asarray(p) > thr).astype(int)
    tpos = int(((yt == 1) & (pred == 1)).sum())
    fpos = int(((yt == 0) & (pred == 1)).sum())
    fneg = int(((yt == 1) & (pred == 0)).sum())
    tneg = int(((yt == 0) & (pred == 0)).sum())
    r1 = tpos / max(tpos + fneg, 1)
    r0 = tneg / max(tneg + fpos, 1)
    return {
        "AUC": float(roc_auc_score(yt, p)),
        "AP": float(average_precision_score(yt, p)),
        "F1_macro": float(f1_score(yt, pred, average="macro")),
        "G_mean": float(math.sqrt(r1 * r0)),
        "precision": float(tpos / max(tpos + fpos, 1)),
        "recall": float(r1),
        "n_alerts": int(pred.sum()),
        "threshold": float(thr),
    }


# Pure-PyTorch GNN models and training loop copied verbatim from v1 code/gnn_amazon.py
def norm_adj(A):
    N = A.shape[0]
    A = (A + sp.identity(N, format='csc')).tocoo()
    deg = np.asarray(A.sum(axis=1)).ravel()
    dinv = 1.0 / np.sqrt(np.where(deg > 0, deg, 1.0))
    rows, cols = A.row, A.col
    vals = dinv[rows] * A.data * dinv[cols]
    i = torch.from_numpy(np.vstack([rows, cols]).astype(np.int64))
    return torch.sparse_coo_tensor(i, torch.from_numpy(vals.astype(np.float32)), (N, N)).coalesce()


class GCN(nn.Module):
    def __init__(self, din, dh=32):
        super().__init__()
        self.w1 = nn.Linear(din, dh); self.w2 = nn.Linear(dh, 2)
    def forward(self, x, adj):
        h = Fn.relu(torch.sparse.mm(adj, self.w1(x)))
        return self.w2(torch.sparse.mm(adj, h))


class RGCN(nn.Module):
    def __init__(self, din, dh=32, rels=('net_upu', 'net_usu', 'net_uvu')):
        super().__init__()
        self.rels = rels
        self.w1 = nn.ModuleDict({r: nn.Linear(din, dh) for r in rels})
        self.w2 = nn.ModuleDict({r: nn.Linear(dh, dh) for r in rels})
        self.s1 = nn.Linear(din, dh); self.s2 = nn.Linear(dh, 2)
    def forward(self, x, adjs):
        h = self.s1(x)
        for r in self.rels:
            h = h + torch.sparse.mm(adjs[r], self.w1[r](x))
        h = Fn.relu(h)
        o = torch.sparse.mm(adjs[self.rels[0]], self.w2[self.rels[0]](h))
        for r in self.rels[1:]:
            o = o + torch.sparse.mm(adjs[r], self.w2[r](h))
        return self.s2(o)


class SAGE(nn.Module):
    def __init__(self, din, dh=32):
        super().__init__()
        self.w1 = nn.Linear(din * 2, dh); self.w2 = nn.Linear(dh * 2, 2)
    def forward(self, x, adj):
        h = Fn.relu(self.w1(torch.cat([x, torch.sparse.mm(adj, x)], dim=1)))
        return self.w2(torch.cat([h, torch.sparse.mm(adj, h)], dim=1))


def train_gnn(model, adjs, x, y, ytr_t, tr_idx, va_idx, epochs=120, lr=0.01, wd=5e-4):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    cw = torch.tensor([1.0, (len(tr_idx) - ytr_t.sum().item()) / max(ytr_t.sum().item(), 1.0)])
    best_va, best_state, patience = -1, None, 0
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        out = model(x, adjs)
        loss = Fn.cross_entropy(out[tr_idx], ytr_t, weight=cw)
        loss.backward(); opt.step()
        if (ep + 1) % 20 == 0:
            model.eval()
            with torch.no_grad():
                pv = Fn.softmax(model(x, adjs)[va_idx], dim=1)[:, 1].numpy()
            auc_v = roc_auc_score(y[va_idx], pv)
            if auc_v > best_va:
                best_va, best_state, patience = auc_v, {k: v.clone() for k, v in model.state_dict().items()}, 0
            else:
                patience += 1
                if patience >= 3:
                    break
    model.load_state_dict(best_state)
    return model


def run_seed(seed):
    t0 = time.time()
    ds = core.load_dataset("amazon")
    pr = core.prepare(ds, seed, disjoint=False)
    y = ds.y
    # Double-check explicit labeled-only stratified split matches core.prepare
    idx = np.arange(3305, len(y))
    assert int(np.sum(idx < 3305)) == 0
    trv, te = train_test_split(idx, test_size=0.4, stratify=y[idx], random_state=seed)
    tr, va = train_test_split(trv, test_size=1 / 3, stratify=y[trv], random_state=seed)
    assert np.array_equal(tr, pr.tr) and np.array_equal(va, pr.va) and np.array_equal(te, pr.te)
    assert int(np.min(np.concatenate([tr, va, te]))) >= 3305

    ytr, yva, yte = y[pr.tr], y[pr.va], y[pr.te]
    # Standardized feature pool (same as core._select_features and v1 experiment_amazon)
    X0 = ds.X
    mu = X0[pr.tr].mean(axis=0); sd = X0[pr.tr].std(axis=0); sd[sd == 0] = 1.0
    Xs = (X0 - mu) / sd

    # FURIA v1 uses unstandardized X for its quantile-based pool; quantiles are scale-invariant
    # but reproduce v1 exact matrix by building on raw X and core's selected top8/top4/keep
    XG_furia = core._select_features(ds, pr.tr, X0)[3]
    # Verify that standardized pool from core matches _select_features ordering
    Vtr_std = pr.Vtr
    Xtr_k, Xva_k, Xte_k = pr.Vtr, pr.Vva, pr.Vte

    out = {
        "dataset": "amazon", "seed": seed, "split": "random",
        "protocol": "FraudAmazon official labeled subset (indices 3305..11943), 40/20/40 stratified",
        "n_train": int(len(pr.tr)), "n_val": int(len(pr.va)), "n_test": int(len(pr.te)),
        "prevalence_test": float(yte.mean()),
        "models": {}, "predictions_npz": None,
    }
    preds = {}

    def add(name, model, Xtr, Xte, thr=0.5):
        p = model.predict_proba(Xte)[:, 1] if hasattr(model, "predict_proba") else None
        out["models"][name] = metr(yte, p, thr)
        preds[name] = p
        return model, p

    # 1) LabelProp on homo graph (seeded on train only) - experiment_amazon.py logic
    A_ = ds.homo + sp.identity(len(y), format='csc')
    dg = np.asarray(A_.sum(axis=1)).ravel(); dg[dg == 0] = 1.0
    S = sp.diags(1.0 / dg) @ A_
    Fm = np.zeros((len(y), 2)); Fm[pr.tr, 0] = 1 - ytr; Fm[pr.tr, 1] = ytr
    Fseed = Fm.copy()
    for _ in range(50):
        Fm = 0.8 * (S @ Fm) + 0.2 * Fseed
    out["models"]["LabelProp"] = metr(yte, Fm[pr.te, 1])
    preds["LabelProp"] = Fm[pr.te, 1]

    # 2) Classical k16 and HGB raw25 - experiment_amazon.py classical()
    add("LR", LogisticRegression(max_iter=2000, class_weight='balanced').fit(Xtr_k, ytr), Xtr_k, Xte_k)
    add("RF", RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample',
                                     n_jobs=1, random_state=seed).fit(Xtr_k, ytr), Xtr_k, Xte_k)
    add("HGB", HistGradientBoostingClassifier(random_state=seed).fit(Xtr_k, ytr), Xtr_k, Xte_k)
    add("MLP", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True,
                             random_state=seed).fit(Xtr_k, ytr), Xtr_k, Xte_k)
    Xraw_tr = Xs[pr.tr]; Xraw_te = Xs[pr.te]
    add("HGB_raw25", HistGradientBoostingClassifier(random_state=seed).fit(Xraw_tr, ytr), Xraw_tr, Xraw_te)

    # 3) DT (val-selected depth), GAM (Spline+LR), EBM0, EBM - interp_baselines_amazon.py
    best = None
    for depth in [3, 4, 5, 6]:
        dt = DecisionTreeClassifier(max_depth=depth, class_weight='balanced',
                                    random_state=seed).fit(Xtr_k, ytr)
        av = roc_auc_score(yva, dt.predict_proba(Xva_k)[:, 1])
        if best is None or av > best[0]:
            best = (av, depth, dt)
    out["models"]["DT"] = metr(yte, best[2].predict_proba(Xte_k)[:, 1])
    out["models"]["DT"]["selected_depth"] = int(best[1])
    preds["DT"] = best[2].predict_proba(Xte_k)[:, 1]

    gam = make_pipeline(SplineTransformer(n_knots=10, degree=3),
                        LogisticRegression(class_weight='balanced', max_iter=3000))
    add("GAM", gam.fit(Xtr_k, ytr), Xtr_k, Xte_k)
    add("EBM0", ExplainableBoostingClassifier(interactions=0, random_state=seed).fit(Xtr_k, ytr), Xtr_k, Xte_k)
    add("EBM", ExplainableBoostingClassifier(random_state=seed).fit(Xtr_k, ytr), Xtr_k, Xte_k)

    # 4) FURIA-inspired (validation max-G-mean threshold, unstandardized pool as in v1)
    furia_XG = XG_furia
    clf = fb.FuzzyRuleLearner().fit(furia_XG[pr.tr][:, pr.keep], ytr)
    pv_f = clf.predict_proba(XG_furia[pr.va][:, pr.keep])[:, 1]
    pt_f = clf.predict_proba(XG_furia[pr.te][:, pr.keep])[:, 1]
    thr_f = fb._best_threshold(yva, pv_f)
    out["models"]["FURIA-inspired"] = metr(yte, pt_f, thr_f)
    preds["FURIA-inspired"] = pt_f

    # 5) GNN baselines on raw 25-dim features (float32, train-stats standardization +1e-6 as v1)
    torch.manual_seed(seed); np.random.seed(seed)
    import scipy.io as sio
    mat = sio.loadmat(str(ROOT / "data" / "Amazon.mat"))
    X32 = mat['features'].toarray().astype(np.float32)
    y32 = y.astype(np.int64)
    ADJ = {'homo': norm_adj(mat['homo'].tocsr())}
    for r in ['net_upu', 'net_usu', 'net_uvu']:
        ADJ[r] = norm_adj(mat[r].tocsr())
    mu32, sd32 = X32[pr.tr].mean(0), X32[pr.tr].std(0) + 1e-6
    x = torch.from_numpy(((X32 - mu32) / sd32).astype(np.float32))
    ytr_t = torch.from_numpy(y32[pr.tr])
    specs = [('GCN', GCN(X32.shape[1]), ADJ['homo']),
             ('R-GCN', RGCN(X32.shape[1]), ADJ),
             ('GraphSAGE', SAGE(X32.shape[1]), ADJ['homo'])]
    for name, model, adjs in specs:
        model = train_gnn(model, adjs, x, y32, ytr_t, pr.tr, pr.va)
        model.eval()
        with torch.no_grad():
            pt_g = Fn.softmax(model(x, adjs)[pr.te], dim=1)[:, 1].numpy()
        out["models"][name] = metr(yte, pt_g)
        preds[name] = pt_g

    out["environment"] = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "numpy": np.__version__, "scipy": __import__("scipy").__version__,
        "sklearn": __import__("sklearn").__version__, "torch": torch.__version__,
        "interpret": _interpret_pkg.__version__,
        "gmean_threshold": 0.5, "furia_threshold_rule": "validation max G-mean",
    }
    out["runtime_sec"] = round(time.time() - t0, 2)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"baselines_labeled_seed{seed}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    np.savez(OUT_DIR / f"baselines_labeled_seed{seed}.npz", yte=yte,
             **{f"p_{k}": v for k, v in preds.items()})
    print(f"seed {seed} done in {out['runtime_sec']}s: " +
          ", ".join(f"{k}={out['models'][k]['AUC']:.4f}" for k in ("LR", "HGB", "EBM", "FURIA-inspired", "GraphSAGE")), flush=True)
    return out


def merge():
    runs = [json.loads((OUT_DIR / f"baselines_labeled_seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    names = list(runs[0]["models"].keys())
    summary = {}
    for mname in names:
        summary[mname] = {}
        for k in ("AUC", "AP", "F1_macro", "G_mean"):
            vals = np.array([r["models"][mname][k] for r in runs], dtype=float)
            summary[mname][k] = [round(float(vals.mean()), 6), round(float(vals.std()), 6)]
    doc = {
        "dataset": "amazon", "split": "random", "seeds": SEEDS,
        "protocol": runs[0]["protocol"],
        "models": summary,
        "environment": runs[0]["environment"],
    }
    (OUT_DIR / "baselines_labeled_summary.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print("saved baselines_labeled_summary.json")
    for k in names:
        print(f"{k:15s} AUC {summary[k]['AUC'][0]:.4f}  AP {summary[k]['AP'][0]:.4f}  F1 {summary[k]['F1_macro'][0]:.4f}  G {summary[k]['G_mean'][0]:.4f}")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg == "merge":
        merge()
    elif arg == "all":
        for s in SEEDS:
            run_seed(s)
        merge()
    else:
        run_seed(int(arg))
