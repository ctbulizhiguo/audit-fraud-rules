# -*- coding: utf-8 -*-
"""
W6 IT2 uncertainty under the formal protocol (40/20/40, 5 seeds).
Per seed: load the validation-selected (C, R_cap) from amazon_seed<seed>.json
and build an IT2 envelope (primary + 5 fold replicas), then on test:
  - centroid AUC / F1 / G-mean
  - risk-coverage: retained-set AUC after abstaining top-u% by U(x),
    u in {0,10,20,30,40,50}
  - Spearman(U, pointwise error) at thr=0.5
Usage: python it2_formal.py <seed|merge>
"""
import json, sys, time
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from scipy.stats import pointbiserialr, spearmanr
from sklearn.model_selection import train_test_split, KFold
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
    return np.array([list(t) for t, _ in cl])

def dense(V, antes, centers, sigmas):
    F = V.shape[1]; fidx = np.arange(F)
    A = np.empty((len(V), len(antes)))
    for r in range(len(antes)):
        a = antes[r]
        z = (V - centers[fidx, a]) / sigmas[fidx, a]
        A[:, r] = np.exp(-0.5 * (z ** 2).mean(axis=1))
    return A

def fis_fit_predict(Xtr, ytr, Xte, C=1.0, R_cap=2000, seed=42):
    centers, sigmas = fit_mfs(Xtr, seed=seed)
    antes = build_rules(Xtr, ytr, centers, sigmas, R_cap)
    cal = LogisticRegression(class_weight='balanced', max_iter=3000, C=C)
    cal.fit(dense(Xtr, antes, centers, sigmas), ytr)
    return cal.predict_proba(dense(Xte, antes, centers, sigmas))[:, 1]

ABST = [0, 10, 20, 30, 40, 50]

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
    keep = np.argsort(-cg)[:16]

    tuned = json.load(open(f'results/amazon_seed{seed}.json'))['tuned']
    C, R_cap = tuned['C'], tuned['R_cap']
    preds = [fis_fit_predict(XG[tr][:, keep], ytr, XG[te][:, keep],
                             C=C, R_cap=R_cap, seed=seed)]
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    for k, (tri_, _) in enumerate(kf.split(XG[tr])):
        preds.append(fis_fit_predict(XG[tr][tri_][:, keep], ytr[tri_],
                                     XG[te][:, keep], C=C, R_cap=R_cap,
                                     seed=seed + k))
    P = np.column_stack(preds)          # (n_test, 6)
    lo, hi = P.min(axis=1), P.max(axis=1)
    cent = P.mean(axis=1)
    U = hi - lo

    out = {'seed': seed, 'tuned': tuned, 'centroid': metrics(yte, cent)}
    np.savez(f'results/scores_5seed/amazon_fis_seed{seed}.npz',
             yte=yte, cent=cent, U=U)
    cov, cov_margin = {}, {}
    order = np.argsort(U, kind='mergesort')
    # Ascending negative margin retains high-confidence (large |cent-0.5|) cases.
    margin_uncertainty = -np.abs(cent - 0.5)
    order_margin = np.argsort(margin_uncertainty, kind='mergesort')
    for u in ABST:
        n_keep = int(round((1 - u / 100) * len(U)))
        kept = np.zeros(len(U), dtype=bool)
        kept[order[:n_keep]] = True
        cov[str(u)] = [round(float(kept.mean()), 4),
                       round(roc_auc_score(yte[kept], cent[kept]), 4)]
        kept_margin = np.zeros(len(U), dtype=bool)
        kept_margin[order_margin[:n_keep]] = True
        cov_margin[str(u)] = [round(float(kept_margin.mean()), 4),
                              round(roc_auc_score(yte[kept_margin], cent[kept_margin]), 4)]
    out['risk_coverage'] = cov
    out['risk_coverage_margin'] = cov_margin
    err = ((cent > 0.5).astype(int) != yte).astype(float)
    out['spearman_U_err'] = round(float(spearmanr(U, err)[0]), 4)
    out['mean_U'] = round(float(U.mean()), 4)
    print(f'seed {seed} done in {time.time()-t0:.0f}s  '
          f'centroid AUC {out["centroid"][0]:.4f}  rho {out["spearman_U_err"]:.3f}', flush=True)
    return out

def merge():
    runs = [json.load(open(f'results/it2f_amazon_seed{s}.json')) for s in SEEDS]
    cent = np.array([r['centroid'] for r in runs])
    print(f"IT2 centroid  AUC {cent[:,0].mean():.4f}±{cent[:,0].std():.4f}  "
          f"F1 {cent[:,1].mean():.4f}±{cent[:,1].std():.4f}  G {cent[:,2].mean():.4f}±{cent[:,2].std():.4f}")
    rc, rc_margin = {}, {}
    for u in ABST:
        arr = np.array([r['risk_coverage'][str(u)] for r in runs])  # (5,2): coverage, AUC
        rc[str(u)] = {'coverage': [round(arr[:, 0].mean(), 4), round(arr[:, 0].std(), 4)],
                      'retained_AUC': [round(arr[:, 1].mean(), 4), round(arr[:, 1].std(), 4)]}
        arr_margin = np.array([r['risk_coverage_margin'][str(u)] for r in runs])
        rc_margin[str(u)] = {'coverage': [round(arr_margin[:, 0].mean(), 4), round(arr_margin[:, 0].std(), 4)],
                             'retained_AUC': [round(arr_margin[:, 1].mean(), 4), round(arr_margin[:, 1].std(), 4)]}
        print(f"abstain {u:2d}%: envelope AUC {arr[:,1].mean():.4f}±{arr[:,1].std():.4f}  "
              f"margin AUC {arr_margin[:,1].mean():.4f}±{arr_margin[:,1].std():.4f}  "
              f"coverage {arr[:,0].mean():.3f}")
    rho = np.array([r['spearman_U_err'] for r in runs])
    mU = np.array([r['mean_U'] for r in runs])
    print(f"Spearman(U,err) {rho.mean():.4f}±{rho.std():.4f}   mean U {mU.mean():.4f}±{mU.std():.4f}")
    json.dump({'protocol': 'same splits and per-seed validation-selected (C,R_cap) as amazon_main_table; envelope = primary + 5 fold replicas; exact retained counts by sorted U; margin control retains largest |centroid-0.5|',
               'seeds': SEEDS,
               'tuned': [r['tuned'] for r in runs],
               'centroid': {'AUC': [round(cent[:, 0].mean(), 4), round(cent[:, 0].std(), 4)],
                            'F1_macro': [round(cent[:, 1].mean(), 4), round(cent[:, 1].std(), 4)],
                            'G_mean': [round(cent[:, 2].mean(), 4), round(cent[:, 2].std(), 4)]},
               'risk_coverage': rc,
               'risk_coverage_margin': rc_margin,
               'spearman_U_err': [round(rho.mean(), 4), round(rho.std(), 4)],
               'mean_U': [round(mU.mean(), 4), round(mU.std(), 4)]},
              open('results/it2_amazon.json', 'w'), indent=2, ensure_ascii=False)
    print('saved -> results/it2_amazon.json')

if __name__ == '__main__':
    arg = sys.argv[1]
    if arg == 'merge':
        merge()
    else:
        seed = int(arg)
        json.dump(run_seed(seed), open(f'results/it2f_amazon_seed{seed}.json', 'w'), indent=2)
        print(f'saved -> results/it2f_amazon_seed{seed}.json')
