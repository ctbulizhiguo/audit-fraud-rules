# -*- coding: utf-8 -*-
"""Runtime-only solver probe for the frozen Yelp sparse candidate gamma=1, C=1.

SAGA receives an explicit constant-100 column and no free intercept, matching
liblinear's penalized synthetic intercept. No test labels or predictions are
used. A cache is written only after convergence and prediction-identity checks.
"""
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from scipy.stats import pointbiserialr

import ablation as base

SEED = 42
GAMMA = 1.0
C = 1.0

idx = np.arange(len(base.y))
trv, te = train_test_split(idx, test_size=0.4, stratify=base.y, random_state=SEED)
tr, va = train_test_split(trv, test_size=1/3, stratify=base.y[trv], random_state=SEED)
ytr, yva = base.y[tr], base.y[va]
cor0 = np.array([abs(pointbiserialr(ytr, base.X[tr, f])[0]) for f in range(base.X.shape[1])])
top8 = np.argsort(-cor0)[:8]
top4 = np.argsort(-cor0)[:4]
XG = base.build_XG(top8, top4)
cg = np.array([abs(pointbiserialr(ytr, XG[tr, f])[0]) for f in range(XG.shape[1])])
keep = np.argsort(-cg)[:16]
centers, sigmas = base.fit_mfs(XG[tr][:, keep], seed=SEED)
antes, cells = base.build_rules(XG[tr][:, keep], ytr, centers, sigmas, 2000)
Atr = base.dense(XG[tr][:, keep], antes, centers, sigmas)
Ava = base.dense(XG[va][:, keep], antes, centers, sigmas)
coverage = np.array([sum(cells[tuple(t.tolist())]) for t in antes]) / len(ytr)
medcov = float(np.median(coverage))
rho = (np.maximum(coverage, 0.1 * medcov) / medcov) ** (-GAMMA)
Ztr = Atr / rho
Zva = Ava / rho
Ztr_aug = np.column_stack([Ztr, np.full(len(Ztr), 100.0)])
Zva_aug = np.column_stack([Zva, np.full(len(Zva), 100.0)])
import joblib
cache_dir = Path('results/audit_sparse_candidates')
cache_dir.mkdir(parents=True, exist_ok=True)
checkpoint_path = cache_dir / f'yelp_s{SEED}_g{GAMMA}_C{C}_saga_checkpoint.joblib'
if checkpoint_path.exists():
    cal = joblib.load(checkpoint_path)
else:
    cal = LogisticRegression(penalty='l1', solver='saga', fit_intercept=False,
                             class_weight='balanced', C=C, random_state=SEED,
                             tol=1e-4, warm_start=True, verbose=0)
    cal.total_epochs_ = 0
remaining = 3000 - cal.total_epochs_
cal.max_iter = min(1200, remaining)
cal.fit(Ztr_aug, ytr)
chunk_epochs = int(cal.n_iter_[0])
cal.total_epochs_ += chunk_epochs
joblib.dump(cal, checkpoint_path)
print(f'SAGA epochs: chunk={chunk_epochs}, total={cal.total_epochs_}', flush=True)
if chunk_epochs == cal.max_iter:
    if cal.total_epochs_ >= 3000:
        raise RuntimeError('SAGA did not converge within 3000 total epochs; candidate cache not written')
    print('Checkpoint saved; rerun this script to continue the same objective.', flush=True)
    raise SystemExit(0)
w = cal.coef_[0, :-1] / rho
w0 = float(cal.coef_[0, -1] * 100.0)
assert np.allclose(cal.decision_function(Zva_aug), w0 + Ava @ w)
pva = expit(w0 + Ava @ w)
out = {'C': C, 'gamma': GAMMA,
       'val': base.model_report(yva, pva),
       'val_alert': base.alert_audit(pva, Ava, w, w0),
       'n_nonzero': int(np.sum(w != 0)),
       'n_effective': int(np.sum(np.abs(w) > 0.01)),
       'solver': 'saga_explicit_penalized_intercept_warm_checkpoints',
       'n_iter': cal.total_epochs_}
cache_dir = Path('results/audit_sparse_candidates')
cache_dir.mkdir(parents=True, exist_ok=True)
cache_path = cache_dir / f'yelp_s{SEED}_g{GAMMA}_C{C}.npz'
np.savez(cache_path, metadata=np.array(json.dumps(out)), w=w, w0=w0, rho=rho)
print(json.dumps(out, indent=2), flush=True)
print('saved ->', cache_path, flush=True)
