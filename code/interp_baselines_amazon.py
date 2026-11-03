# -*- coding: utf-8 -*-
"""
INS revision: interpretable-by-design baselines on FraudAmazon, same k16 input.
Protocol mirrors experiment_amazon.py: 40/20/40 stratified, 5 seeds,
z-score with TRAIN stats only, train-only feature selection.

Usage: python interp_baselines_amazon.py <seed>   -> results/ins_interp_amz_seed<seed>.json
       python interp_baselines_amazon.py merge    -> results/ins_interp_amazon.json
"""
import json, sys, time
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from scipy.stats import pointbiserialr
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, f1_score, recall_score
from interpret.glassbox import ExplainableBoostingClassifier

SEEDS = [42, 7, 123, 2024, 555]

m = sio.loadmat('data/Amazon.mat')
X0 = m['features'].toarray().astype(np.float64)
y = m['label'].ravel().astype(int)
rels = {r: m[r].tocsr() for r in ['net_upu', 'net_usu', 'net_uvu']}
DEG = {}
for name, A in rels.items():
    deg = np.asarray(A.sum(axis=1)).ravel()
    DEG[name] = (np.log1p(deg), sp.diags(1.0 / np.where(deg > 0, deg, 1.0)), A)

def metrics(yt, p, thr=0.5):
    pred = (p > thr).astype(int)
    return (roc_auc_score(yt, p),
            f1_score(yt, pred, average='macro'),
            float(np.sqrt(recall_score(yt, pred, pos_label=1) * recall_score(yt, pred, pos_label=0))))

def run_seed(seed):
    t0 = time.time()
    idx = np.arange(len(y))
    trv, te = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=1 / 3, stratify=y[trv], random_state=seed)
    ytr, yva, yte = y[tr], y[va], y[te]

    mu = X0[tr].mean(axis=0); sd = X0[tr].std(axis=0); sd[sd == 0] = 1.0
    X = (X0 - mu) / sd

    cor0 = np.array([abs(pointbiserialr(ytr, X[tr, f])[0]) for f in range(X.shape[1])])
    top8 = np.argsort(-cor0)[:8]; top4 = np.argsort(-cor0)[:4]
    feats = []
    for name in ['net_upu', 'net_usu', 'net_uvu']:
        logdeg, Dinv, A = DEG[name]
        feats.append(logdeg)
        NB = Dinv @ A @ X[:, top4]
        feats.extend([NB[:, j] for j in range(4)])
    XG = np.column_stack([X[:, top8]] + feats)
    cg = np.array([abs(pointbiserialr(ytr, XG[tr, f])[0]) for f in range(XG.shape[1])])
    keep = np.argsort(-cg)[:16]
    Xtr, Xva, Xte = XG[tr][:, keep], XG[va][:, keep], XG[te][:, keep]

    out = {'seed': seed}

    best = None
    for depth in [3, 4, 5, 6]:
        dt = DecisionTreeClassifier(max_depth=depth, class_weight='balanced',
                                    random_state=seed).fit(Xtr, ytr)
        av = roc_auc_score(yva, dt.predict_proba(Xva)[:, 1])
        if best is None or av > best[0]:
            best = (av, depth, dt)
    out['DT'] = metrics(yte, best[2].predict_proba(Xte)[:, 1])
    out['DT_depth'] = best[1]

    gam = make_pipeline(SplineTransformer(n_knots=10, degree=3),
                        LogisticRegression(class_weight='balanced', max_iter=3000))
    gam.fit(Xtr, ytr)
    out['GAM'] = metrics(yte, gam.predict_proba(Xte)[:, 1])

    ebm0 = ExplainableBoostingClassifier(interactions=0, random_state=seed)
    ebm0.fit(Xtr, ytr)
    out['EBM0'] = metrics(yte, ebm0.predict_proba(Xte)[:, 1])

    ebm = ExplainableBoostingClassifier(random_state=seed)
    ebm.fit(Xtr, ytr)
    out['EBM'] = metrics(yte, ebm.predict_proba(Xte)[:, 1])

    print(f"seed {seed} done in {time.time()-t0:.0f}s "
          f"DT={out['DT'][0]:.4f} GAM={out['GAM'][0]:.4f} "
          f"EBM0={out['EBM0'][0]:.4f} EBM={out['EBM'][0]:.4f}", flush=True)
    return out

def merge():
    runs = [json.load(open(f'results/ins_interp_amz_seed{s}.json')) for s in SEEDS]
    table = {}
    for k in ['DT', 'GAM', 'EBM0', 'EBM']:
        arr = np.array([r[k] for r in runs])
        table[k] = {'AUC': [round(arr[:, 0].mean(), 4), round(arr[:, 0].std(), 4)],
                    'F1_macro': [round(arr[:, 1].mean(), 4), round(arr[:, 1].std(), 4)],
                    'G_mean': [round(arr[:, 2].mean(), 4), round(arr[:, 2].std(), 4)]}
        print(f"{k:6s} AUC {arr[:,0].mean():.4f}±{arr[:,0].std():.4f}  "
              f"F1 {arr[:,1].mean():.4f}±{arr[:,1].std():.4f}  "
              f"G {arr[:,2].mean():.4f}±{arr[:,2].std():.4f}")
    json.dump({'protocol': 'FraudAmazon 40/20/40, k16 interpretable input, 5 seeds; '
                           'same splits as experiment_amazon',
               'seeds': SEEDS,
               'DT_depth': [r['DT_depth'] for r in runs],
               'table': table},
              open('results/ins_interp_amazon.json', 'w'), indent=2)
    print('saved -> results/ins_interp_amazon.json')

if __name__ == '__main__':
    arg = sys.argv[1]
    if arg == 'merge':
        merge()
    else:
        seed = int(arg)
        out = run_seed(seed)
        json.dump(out, open(f'results/ins_interp_amz_seed{seed}.json', 'w'), indent=2)
        print(f'saved -> results/ins_interp_amz_seed{seed}.json')
