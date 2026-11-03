# -*- coding: utf-8 -*-
"""
W6 formal experiment v2 (leakage-fixed): YelpChi, stratified 40/20/40, 5 seeds.
Fix vs v1: top8/top4 raw-feature selection for graph aggregates now uses
TRAIN split only (was computed once on full y -> mild label leakage).
Also folds the full-feature classical runs (raw25 / enriched-full) into the
same protocol so all numbers in the paper come from one script.

Usage: python experiment_formal2.py <seed>   -> results/amazon_seed<seed>.json
       python experiment_formal2.py merge    -> results/amazon_main_table.json
"""
import json, sys, time
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from scipy.stats import pointbiserialr
from sklearn.model_selection import train_test_split, KFold
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, f1_score, recall_score

SEEDS = [42, 7, 123, 2024, 555]

m = sio.loadmat('data/Amazon.mat')
X = m['features'].toarray().astype(np.float64)
y = m['label'].ravel().astype(int)
rels = {r: m[r].tocsr() for r in ['net_upu', 'net_usu', 'net_uvu']}
homo = m['homo'].tocsr()

# label-free degree features, computed once
DEG = {}
for name, A in rels.items():
    deg = np.asarray(A.sum(axis=1)).ravel()
    DEG[name] = (np.log1p(deg), sp.diags(1.0 / np.where(deg > 0, deg, 1.0)), A)

def build_XG(top8, top4):
    feats = []
    for name in ['net_upu', 'net_usu', 'net_uvu']:
        logdeg, Dinv, A = DEG[name]
        feats.append(logdeg)
        NB = Dinv @ A @ X[:, top4]
        feats.extend([NB[:, j] for j in range(4)])
    return np.column_stack([X[:, top8]] + feats)  # 8 + 3*(1+4) = 23 dims

def metrics(yt, p, thr=0.5):
    pred = (p > thr).astype(int)
    return (roc_auc_score(yt, p),
            f1_score(yt, pred, average='macro'),
            float(np.sqrt(recall_score(yt, pred, pos_label=1) * recall_score(yt, pred, pos_label=0))))

# ---------- FIS machinery ----------
def fit_mfs(V, KT=3, seed=42):
    F = V.shape[1]
    centers = np.zeros((F, KT)); sigmas = np.zeros((F, KT))
    for f in range(F):
        v = V[:, f].reshape(-1, 1)
        km = KMeans(n_clusters=KT, n_init=8, random_state=seed).fit(v)
        order = np.argsort(km.cluster_centers_.ravel())
        centers[f] = km.cluster_centers_.ravel()[order]
        lab = km.labels_
        gstd = max(v.std(), 1e-3)
        for k in range(KT):
            mb = v[lab == order[k]]
            sigmas[f, k] = max(mb.std() if len(mb) > 1 else 0.3 * gstd, 0.05 * gstd)
    return centers, sigmas

def build_rules(V, yv, centers, sigmas, R_cap):
    mem = np.exp(-0.5 * ((V[:, :, None] - centers[None]) / sigmas[None]) ** 2)
    ante = mem.argmax(axis=2)
    s_all = np.take_along_axis(mem, ante[:, :, None], 2).squeeze(2).prod(axis=1)
    cells = {}
    for i in range(len(V)):
        t = tuple(ante[i].tolist())
        c = cells.setdefault(t, [0.0, 0.0]); c[yv[i]] += s_all[i]
    cl = sorted(cells.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))[:R_cap]
    return np.array([list(t) for t, _ in cl])

def dense(V, antes, centers, sigmas):
    F = V.shape[1]; fidx = np.arange(F)
    A = np.empty((len(V), len(antes)))
    for r in range(len(antes)):
        a = antes[r]
        z = (V - centers[fidx, a]) / sigmas[fidx, a]
        A[:, r] = np.exp(-0.5 * (z ** 2).mean(axis=1))
    return A

def fis_fit_predict(Xtr, ytr, Xte, keep, C=0.3, R_cap=2000, seed=42):
    centers, sigmas = fit_mfs(Xtr[:, keep], seed=seed)
    antes = build_rules(Xtr[:, keep], ytr, centers, sigmas, R_cap)
    cal = LogisticRegression(class_weight='balanced', max_iter=3000, C=C)
    cal.fit(dense(Xtr[:, keep], antes, centers, sigmas), ytr)
    return cal.predict_proba(dense(Xte[:, keep], antes, centers, sigmas))[:, 1]

def classical(tag, Xtr, ytr, Xte, yte, seed):
    lr = LogisticRegression(max_iter=2000, class_weight='balanced').fit(Xtr, ytr)
    rf = RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample',
                                n_jobs=-1, random_state=seed).fit(Xtr, ytr)
    gb = HistGradientBoostingClassifier(random_state=seed).fit(Xtr, ytr)
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True,
                        random_state=seed).fit(Xtr, ytr)
    return {tag + '_LR': metrics(yte, lr.predict_proba(Xte)[:, 1]),
            tag + '_RF': metrics(yte, rf.predict_proba(Xte)[:, 1]),
            tag + '_HGB': metrics(yte, gb.predict_proba(Xte)[:, 1]),
            tag + '_MLP': metrics(yte, mlp.predict_proba(Xte)[:, 1])}

def run_seed(seed):
    t0 = time.time()
    idx = np.arange(len(y))
    trv, te = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=1/3, stratify=y[trv], random_state=seed)
    ytr, yva, yte = y[tr], y[va], y[te]

    # Amazon features are heavy-tailed (max ~5525): z-score with TRAIN stats only.
    global X
    mu = X[tr].mean(axis=0); sd = X[tr].std(axis=0); sd[sd == 0] = 1.0
    X = (X - mu) / sd

    # --- leakage fix: feature selection on TRAIN only ---
    cor0 = np.array([abs(pointbiserialr(ytr, X[tr, f])[0]) for f in range(X.shape[1])])
    top8 = np.argsort(-cor0)[:8]; top4 = np.argsort(-cor0)[:4]
    XG = build_XG(top8, top4)
    cg = np.array([abs(pointbiserialr(ytr, XG[tr, f])[0]) for f in range(XG.shape[1])])
    keep = np.argsort(-cg)[:16]

    out = {'seed': seed, 'top8': top8.tolist(), 'keep': keep.tolist()}

    # 1) interpretable-constrained 16-dim input: classical + FIS family
    out.update(classical('k16', XG[tr][:, keep], ytr, XG[te][:, keep], yte, seed))

    # 2) full enriched 23-dim and raw 25-dim for classical models (fairness ref)
    out.update(classical('full23', XG[tr], ytr, XG[te], yte, seed))
    out.update(classical('raw25', X[tr], ytr, X[te], yte, seed))

    # 3) label propagation on homo graph
    A_ = homo + sp.identity(len(y), format='csc')
    dg = np.asarray(A_.sum(axis=1)).ravel(); dg[dg == 0] = 1.0
    S = sp.diags(1.0 / dg) @ A_
    Fm = np.zeros((len(y), 2)); Fm[tr, 0] = 1 - ytr; Fm[tr, 1] = ytr
    Fseed = Fm.copy()
    for _ in range(50):
        Fm = 0.8 * (S @ Fm) + 0.2 * Fseed
    out['LabelProp'] = metrics(yte, Fm[te, 1])

    # 4) FIS: tune (C, R_cap) on val
    best = None
    for C in [0.1, 0.3, 1.0]:
        for R_cap in [1000, 2000]:
            pv = fis_fit_predict(XG[tr], ytr, XG[va], keep, C=C, R_cap=R_cap, seed=seed)
            auc_v = roc_auc_score(yva, pv)
            if best is None or auc_v > best[0]:
                best = (auc_v, C, R_cap)
    _, C, R_cap = best
    out['tuned'] = {'C': C, 'R_cap': R_cap, 'val_AUC': round(float(best[0]), 4)}
    out['FIS'] = metrics(yte, fis_fit_predict(XG[tr], ytr, XG[te], keep, C=C, R_cap=R_cap, seed=seed))

    # 5) IT2-FIS: envelope of primary + 5 fold models
    preds = [fis_fit_predict(XG[tr], ytr, XG[te], keep, C=C, R_cap=R_cap, seed=seed)]
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    for k, (tri_, _) in enumerate(kf.split(XG[tr])):
        preds.append(fis_fit_predict(XG[tr][tri_], ytr[tri_], XG[te], keep,
                                     C=C, R_cap=R_cap, seed=seed + k))
    P = np.column_stack(preds)
    out['IT2-FIS'] = metrics(yte, P.mean(axis=1))

    print(f'seed {seed} done in {time.time()-t0:.0f}s', flush=True)
    return out

def merge():
    runs = [json.load(open(f'results/amazon_seed{s}.json')) for s in SEEDS]
    keys = [k for k in runs[0] if k not in ('seed', 'top8', 'keep', 'tuned')]
    table = {}
    for k in keys:
        arr = np.array([r[k] for r in runs])  # (5, 3)
        table[k] = {'AUC': [round(arr[:, 0].mean(), 4), round(arr[:, 0].std(), 4)],
                    'F1_macro': [round(arr[:, 1].mean(), 4), round(arr[:, 1].std(), 4)],
                    'G_mean': [round(arr[:, 2].mean(), 4), round(arr[:, 2].std(), 4)]}
        print(f"{k:14s} AUC {arr[:,0].mean():.4f}±{arr[:,0].std():.4f}  "
              f"F1 {arr[:,1].mean():.4f}±{arr[:,1].std():.4f}  "
              f"G {arr[:,2].mean():.4f}±{arr[:,2].std():.4f}")
    json.dump({'protocol': 'Amazon (FraudAmazon) 40/20/40 stratified, z-scored with train stats, 5 seeds; leakage-fixed (train-only feature selection); '
                           'k16 = interpretable 16-dim input shared by classical & FIS; full23/raw25 = fairness reference',
               'seeds': SEEDS, 'tuned': [r['tuned'] for r in runs], 'table': table},
              open('results/amazon_main_table.json', 'w'), indent=2, ensure_ascii=False)
    print('saved -> results/amazon_main_table.json')

if __name__ == '__main__':
    arg = sys.argv[1]
    if arg == 'merge':
        merge()
    else:
        seed = int(arg)
        out = run_seed(seed)
        json.dump(out, open(f'results/amazon_seed{seed}.json', 'w'), indent=2)
        print(f'saved -> results/amazon_seed{seed}.json')
