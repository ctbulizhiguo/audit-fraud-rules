# -*- coding: utf-8 -*-
"""
W6 ablation of the FIS detector under the formal protocol (40/20/40, 5 seeds).
Variants (all train-only feature selection, C=1.0 unless tuned):
  A1 full            : V4 arch, k16 enriched (reference = formal2 FIS)
  A2 no-graph        : top-16 raw features only (no degree/neighbour aggr)
  A3 rules-200/500/1000 : R_cap sweep
  A4 product-tnorm   : product activation instead of geometric-mean dense
  A5 no-calibration  : consequent class-ratio voting instead of LR head
  A6 IT2-off-vs-on   : taken from formal2 (FIS vs IT2-FIS), not repeated here
Usage: python ablation.py <seed|merge>
"""
import json, sys, time
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from scipy.stats import pointbiserialr
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, recall_score

SEEDS = [42, 7, 123, 2024, 555]

m = sio.loadmat('data/Amazon.mat')
X = m['features'].toarray().astype(np.float64)
y = m['label'].ravel().astype(int)
rels = {r: m[r].tocsr() for r in ['net_upu', 'net_usu', 'net_uvu']}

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
    return np.column_stack([X[:, top8]] + feats)

def metrics(yt, p, thr=0.5):
    pred = (p > thr).astype(int)
    return (roc_auc_score(yt, p),
            f1_score(yt, pred, average='macro'),
            float(np.sqrt(recall_score(yt, pred, pos_label=1) * recall_score(yt, pred, pos_label=0))))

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
    return np.array([list(t) for t, _ in cl]), cells

def dense(V, antes, centers, sigmas, tnorm='geo'):
    F = V.shape[1]; fidx = np.arange(F)
    A = np.empty((len(V), len(antes)))
    for r in range(len(antes)):
        a = antes[r]
        z = (V - centers[fidx, a]) / sigmas[fidx, a]
        if tnorm == 'geo':
            A[:, r] = np.exp(-0.5 * (z ** 2).mean(axis=1))
        else:  # product
            A[:, r] = np.exp(-0.5 * (z ** 2).sum(axis=1))
    return A

def fis(Xtr, ytr, Xte, C=1.0, R_cap=2000, seed=42, tnorm='geo', calib=True):
    centers, sigmas = fit_mfs(Xtr, seed=seed)
    antes, cells = build_rules(Xtr, ytr, centers, sigmas, R_cap)
    Atr = dense(Xtr, antes, centers, sigmas, tnorm)
    Ate = dense(Xte, antes, centers, sigmas, tnorm)
    if calib:
        cal = LogisticRegression(class_weight='balanced', max_iter=3000, C=C)
        cal.fit(Atr, ytr)
        return cal.predict_proba(Ate)[:, 1]
    # consequent voting: each rule's fake-mass share
    cons = []
    for t in antes:
        g, f = cells[tuple(t.tolist())]
        cons.append(f / max(g + f, 1e-9))
    cons = np.array(cons)
    num = Ate @ cons
    den = Ate.sum(axis=1)
    return num / np.where(den > 1e-12, den, 1.0)

def run_seed(seed):
    t0 = time.time()
    idx = np.arange(len(y))
    trv, te = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=1/3, stratify=y[trv], random_state=seed)
    ytr, yte = y[tr], y[te]

    global X
    mu = X[tr].mean(axis=0); sd = X[tr].std(axis=0); sd[sd == 0] = 1.0
    X = (X - mu) / sd

    cor0 = np.array([abs(pointbiserialr(ytr, X[tr, f])[0]) for f in range(X.shape[1])])
    top8 = np.argsort(-cor0)[:8]; top4 = np.argsort(-cor0)[:4]
    XG = build_XG(top8, top4)
    cg = np.array([abs(pointbiserialr(ytr, XG[tr, f])[0]) for f in range(XG.shape[1])])
    keep16 = np.argsort(-cg)[:16]
    craw = np.array([abs(pointbiserialr(ytr, X[tr, f])[0]) for f in range(X.shape[1])])
    keep_raw16 = np.argsort(-craw)[:16]

    out = {'seed': seed}
    out['A1_full'] = metrics(yte, fis(XG[tr][:, keep16], ytr, XG[te][:, keep16], seed=seed))
    out['A2_no_graph'] = metrics(yte, fis(X[tr][:, keep_raw16], ytr, X[te][:, keep_raw16], seed=seed))
    for R in [200, 500, 1000]:
        out[f'A3_rules{R}'] = metrics(yte, fis(XG[tr][:, keep16], ytr, XG[te][:, keep16], R_cap=R, seed=seed))
    out['A4_prod_tnorm'] = metrics(yte, fis(XG[tr][:, keep16], ytr, XG[te][:, keep16], tnorm='prod', seed=seed))
    out['A5_no_calib'] = metrics(yte, fis(XG[tr][:, keep16], ytr, XG[te][:, keep16], calib=False, seed=seed))
    print(f'seed {seed} done in {time.time()-t0:.0f}s', flush=True)
    return out

def merge():
    runs = [json.load(open(f'results/abl_amazon_seed{s}.json')) for s in SEEDS]
    table = {}
    for k in runs[0]:
        if k == 'seed':
            continue
        arr = np.array([r[k] for r in runs])
        table[k] = {'AUC': [round(arr[:, 0].mean(), 4), round(arr[:, 0].std(), 4)],
                    'F1_macro': [round(arr[:, 1].mean(), 4), round(arr[:, 1].std(), 4)],
                    'G_mean': [round(arr[:, 2].mean(), 4), round(arr[:, 2].std(), 4)]}
        print(f"{k:16s} AUC {arr[:,0].mean():.4f}±{arr[:,0].std():.4f}  "
              f"F1 {arr[:,1].mean():.4f}±{arr[:,1].std():.4f}  G {arr[:,2].mean():.4f}±{arr[:,2].std():.4f}")
    json.dump({'protocol': 'same splits as formal_main_table; C=1.0 fixed (val-chosen in all seeds)',
               'seeds': SEEDS, 'table': table},
              open('results/ablation_amazon.json', 'w'), indent=2, ensure_ascii=False)
    print('saved -> results/ablation_amazon.json')

if __name__ == '__main__':
    arg = sys.argv[1]
    if arg == 'merge':
        merge()
    else:
        seed = int(arg)
        json.dump(run_seed(seed), open(f'results/abl_amazon_seed{seed}.json', 'w'), indent=2)
        print(f'saved -> results/abl_amazon_seed{seed}.json')
