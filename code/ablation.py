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

m = sio.loadmat('data/YelpChi.mat')
X = m['features'].toarray().astype(np.float64)
y = m['label'].ravel().astype(int)
rels = {r: m[r].tocsr() for r in ['net_rur', 'net_rtr', 'net_rsr']}

DEG = {}
for name, A in rels.items():
    deg = np.asarray(A.sum(axis=1)).ravel()
    DEG[name] = (np.log1p(deg), sp.diags(1.0 / np.where(deg > 0, deg, 1.0)), A)

def build_XG(top8, top4):
    feats = []
    for name in ['net_rur', 'net_rtr', 'net_rsr']:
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

def homophily(A, tr, ytr):
    """Training-only agreement and exact fixed-graph random-label null."""
    edges = A[tr][:, tr].tocoo()
    keep = edges.row != edges.col
    row, col = edges.row[keep], edges.col[keep]
    weight = np.asarray(edges.data[keep], dtype=float)
    observed = float(np.dot(weight, ytr[row] == ytr[col]) / weight.sum())
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    null = (n1 * (n1 - 1) + n0 * (n0 - 1)) / (len(ytr) * (len(ytr) - 1))
    return {'train_edges': int(len(weight)), 'observed': observed,
            'random_label_null': float(null), 'excess': observed - float(null)}


def run_seed(seed):
    t0 = time.time()
    idx = np.arange(len(y))
    trv, te = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=1/3, stratify=y[trv], random_state=seed)
    ytr, yte = y[tr], y[te]

    cor0 = np.array([abs(pointbiserialr(ytr, X[tr, f])[0]) for f in range(X.shape[1])])
    top8 = np.argsort(-cor0)[:8]; top4 = np.argsort(-cor0)[:4]
    XG = build_XG(top8, top4)
    cg = np.array([abs(pointbiserialr(ytr, XG[tr, f])[0]) for f in range(XG.shape[1])])
    keep16 = np.argsort(-cg)[:16]
    craw = np.array([abs(pointbiserialr(ytr, X[tr, f])[0]) for f in range(X.shape[1])])
    keep_raw16 = np.argsort(-craw)[:16]

    out = {'seed': seed, 'homophily': {}}
    for tag, name in zip(['RUR', 'RTR', 'RSR'], ['net_rur', 'net_rtr', 'net_rsr']):
        out['homophily'][tag] = homophily(rels[name], tr, ytr)
    out['A1_full'] = metrics(yte, fis(XG[tr][:, keep16], ytr, XG[te][:, keep16], seed=seed))
    out['A2_no_graph'] = metrics(yte, fis(X[tr][:, keep_raw16], ytr, X[te][:, keep_raw16], seed=seed))
    for R in [200, 500, 1000]:
        out[f'A3_rules{R}'] = metrics(yte, fis(XG[tr][:, keep16], ytr, XG[te][:, keep16], R_cap=R, seed=seed))
    out['A4_prod_tnorm'] = metrics(yte, fis(XG[tr][:, keep16], ytr, XG[te][:, keep16], tnorm='prod', seed=seed))
    out['A5_no_calib'] = metrics(yte, fis(XG[tr][:, keep16], ytr, XG[te][:, keep16], calib=False, seed=seed))
    for tag, start in [('RUR', 8), ('RTR', 13), ('RSR', 18)]:
        reduced = np.delete(XG, np.arange(start, start + 5), axis=1)
        cr = np.array([abs(pointbiserialr(ytr, reduced[tr, f])[0])
                       for f in range(reduced.shape[1])])
        kr = np.argsort(-cr)[:16]
        out[f'A7_no_{tag}'] = metrics(
            yte, fis(reduced[tr][:, kr], ytr, reduced[te][:, kr], seed=seed))
    print(f'seed {seed} done in {time.time()-t0:.0f}s', flush=True)
    return out

def merge():
    runs = [json.load(open(f'results/abl_seed{s}.json')) for s in SEEDS]
    table = {}
    for k in runs[0]:
        if k in ('seed', 'homophily'):
            continue
        arr = np.array([r[k] for r in runs])
        table[k] = {'AUC': [round(arr[:, 0].mean(), 4), round(arr[:, 0].std(), 4)],
                    'F1_macro': [round(arr[:, 1].mean(), 4), round(arr[:, 1].std(), 4)],
                    'G_mean': [round(arr[:, 2].mean(), 4), round(arr[:, 2].std(), 4)]}
        print(f"{k:16s} AUC {arr[:,0].mean():.4f}±{arr[:,0].std():.4f}  "
              f"F1 {arr[:,1].mean():.4f}±{arr[:,1].std():.4f}  G {arr[:,2].mean():.4f}±{arr[:,2].std():.4f}")
    hom = {}
    for tag in ['RUR', 'RTR', 'RSR']:
        obs = np.array([r['homophily'][tag]['observed'] for r in runs])
        null = np.array([r['homophily'][tag]['random_label_null'] for r in runs])
        hom[tag] = {'observed': [round(obs.mean(), 4), round(obs.std(), 4)],
                    'random_label_null': [round(null.mean(), 4), round(null.std(), 4)],
                    'excess': [round((obs - null).mean(), 4), round((obs - null).std(), 4)]}
    json.dump({'protocol': 'same splits as formal_main_table; C=1.0 fixed (val-chosen in all seeds); per-graph variants reselect k16 after removal; homophily uses training labels only',
               'seeds': SEEDS, 'table': table, 'homophily': hom},
              open('results/ablation.json', 'w'), indent=2, ensure_ascii=False)
    print('saved -> results/ablation.json')


def relation_mechanism():
    from scipy.stats import spearmanr
    rows = []
    for dataset, path, tags in [('YelpChi', 'ablation.json', ['RUR', 'RTR', 'RSR']),
                                ('FraudAmazon', 'ablation_amazon.json', ['UPU', 'USU', 'UVU'])]:
        doc = json.load(open(f'results/{path}'))
        for tag in tags:
            rows.append({'dataset': dataset, 'graph': tag,
                         'excess_homophily': doc['homophily'][tag]['excess'][0],
                         'delta_auc': round(doc['table']['A1_full']['AUC'][0]
                                            - doc['table'][f'A7_no_{tag}']['AUC'][0], 4)})
    rho = spearmanr([r['excess_homophily'] for r in rows],
                    [r['delta_auc'] for r in rows])[0]
    out = {'scope': 'Six graph types nested in two datasets; exploratory descriptive evidence, not independent confirmatory samples or a test of equilibrium regimes',
           'spearman_excess_homophily_vs_delta_auc': round(float(rho), 4),
           'rows': rows}
    json.dump(out, open('results/relation_mechanism.json', 'w'), indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


SPARSE_PROTOCOL = {
    'status': 'frozen_before_test_evaluation',
    'objective': 'balanced log-loss + (1/C) sum_r rho_r |w_r|',
    'penalty': 'rho=(max(coverage,0.1*median_coverage)/median_coverage)^(-gamma)',
    'C_grid': [0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
    'gamma_grid': [0.0, 0.5, 1.0],
    'constraints': {'AUC_drop_max': 0.005, 'G_mean_drop_max': 0.02},
    'selection': 'min validation material rules per alert, min global effective rules, max validation AUC, max validation G-mean, min gamma, min C',
    'solver': 'liblinear L1, balanced classes, intercept_scaling=100, max_iter=3000',
    'uniform_L1_control': 'gamma=0',
    'runtime_only_exclusion_fixed_before_complete_test_evaluation': {
        'candidates': [{'gamma': 1.0, 'C': 1.0}],
        'scope': 'YelpChi all seeds',
        'reason': 'liblinear exceeded 300 s on seed 42; an objective-matched SAGA probe with explicit penalized intercept also failed to converge within 3000 total epochs',
        'action': 'exclude from selection; never use nonconverged weights',
    },
}


def alert_audit(prob, A, w, w0):
    """Audit burden with exactly the published material-rule convention."""
    alert_idx = np.where(prob > 0.5)[0]
    if len(alert_idx) == 0:
        return {'n_alerts': 0, 'material_median': 0.0, 'material_q25': 0.0,
                'material_q75': 0.0, 'top8_mass_median': 0.0,
                'residual_median': 0.0}
    contrib = A[alert_idx] * w
    logit = w0 + A[alert_idx] @ w
    # Vectorized top-5 positive/top-3 negative sums are order-invariant
    # and exactly match the original per-alert rule-display convention.
    pos5 = np.partition(contrib, -5, axis=1)[:, -5:]
    neg3 = np.partition(contrib, 2, axis=1)[:, :3]
    shown = np.where(pos5 > 1e-3, pos5, 0.0).sum(axis=1)
    shown += np.where(neg3 < -1e-3, neg3, 0.0).sum(axis=1)
    abs_c = np.abs(contrib)
    top8 = np.partition(abs_c, -8, axis=1)[:, -8:]
    a = np.column_stack([
        (abs_c > 0.01).sum(axis=1),
        top8.sum(axis=1) / np.maximum(abs_c.sum(axis=1), 1e-12),
        np.abs(logit - w0 - shown),
    ])
    return {'n_alerts': int(len(a)),
            'material_median': float(np.median(a[:, 0])),
            'material_q25': float(np.quantile(a[:, 0], 0.25)),
            'material_q75': float(np.quantile(a[:, 0], 0.75)),
            'top8_mass_median': float(np.median(a[:, 1])),
            'residual_median': float(np.median(a[:, 2]))}


def model_report(yt, prob):
    m = metrics(yt, prob)
    return {'AUC': float(m[0]), 'F1_macro': float(m[1]), 'G_mean': float(m[2])}


def sparse_seed(seed, only=None):
    """Coverage-adaptive L1 head; selection uses validation data only."""
    from scipy.special import expit
    from pathlib import Path
    t0 = time.time()
    idx = np.arange(len(y))
    trv, te = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=1/3, stratify=y[trv], random_state=seed)
    ytr, yva, yte = y[tr], y[va], y[te]
    cor0 = np.array([abs(pointbiserialr(ytr, X[tr, f])[0]) for f in range(X.shape[1])])
    top8 = np.argsort(-cor0)[:8]; top4 = np.argsort(-cor0)[:4]
    XG = build_XG(top8, top4)
    cg = np.array([abs(pointbiserialr(ytr, XG[tr, f])[0]) for f in range(XG.shape[1])])
    keep = np.argsort(-cg)[:16]
    centers, sigmas = fit_mfs(XG[tr][:, keep], seed=seed)
    antes, cells = build_rules(XG[tr][:, keep], ytr, centers, sigmas, 2000)
    Atr = dense(XG[tr][:, keep], antes, centers, sigmas)
    Ava = dense(XG[va][:, keep], antes, centers, sigmas)
    Ate = dense(XG[te][:, keep], antes, centers, sigmas)
    coverage = np.array([sum(cells[tuple(t.tolist())]) for t in antes]) / len(ytr)
    medcov = float(np.median(coverage))

    dense_cal = LogisticRegression(class_weight='balanced', max_iter=3000, C=1.0)
    dense_cal.fit(Atr, ytr)
    dw = dense_cal.coef_[0]; dw0 = float(dense_cal.intercept_[0])
    pva_dense = dense_cal.predict_proba(Ava)[:, 1]
    pte_dense = dense_cal.predict_proba(Ate)[:, 1]
    dense_val = model_report(yva, pva_dense)
    dense_out = {
        'val': dense_val, 'test': model_report(yte, pte_dense),
        'val_alert': alert_audit(pva_dense, Ava, dw, dw0),
        'test_alert': alert_audit(pte_dense, Ate, dw, dw0),
        'n_nonzero': int(np.sum(dw != 0)),
        'n_effective': int(np.sum(np.abs(dw) > 0.01)),
        'coverage_effective_median': float(np.median(coverage[np.abs(dw) > 0.01])),
    }

    from joblib import Parallel, delayed
    cache_dir = Path('results/audit_sparse_candidates')
    cache_dir.mkdir(parents=True, exist_ok=True)
    def fit_candidate(gamma, C):
        cache_path = cache_dir / f'yelp_s{seed}_g{gamma}_C{C}.npz'
        if cache_path.exists():
            cached = np.load(cache_path, allow_pickle=False)
            out = json.loads(str(cached['metadata'].item()))
            out.update({'_w': cached['w'], '_w0': float(cached['w0']),
                        '_rho': cached['rho']})
            print(f'Yelp seed {seed}: loaded gamma={gamma} C={C}', flush=True)
            return out
        rho = (np.maximum(coverage, 0.1 * medcov) / medcov) ** (-gamma)
        Ztr, Zva = Atr / rho, Ava / rho
        cal = LogisticRegression(penalty='l1', solver='liblinear',
            class_weight='balanced', max_iter=3000, C=C,
            intercept_scaling=100, random_state=seed)
        cal.fit(Ztr, ytr)
        w = cal.coef_[0] / rho; w0 = float(cal.intercept_[0])
        assert np.allclose(cal.decision_function(Zva), w0 + Ava @ w)
        pva = expit(w0 + Ava @ w)
        val = model_report(yva, pva)
        va_alert = alert_audit(pva, Ava, w, w0)
        out = {'C': C, 'gamma': gamma, 'val': val,
            'val_alert': va_alert, 'n_nonzero': int(np.sum(w != 0)),
            'n_effective': int(np.sum(np.abs(w) > 0.01))}
        np.savez(cache_path, metadata=np.array(json.dumps(out)),
                 w=w, w0=w0, rho=rho)
        print(f'Yelp seed {seed}: finished gamma={gamma} C={C} '
              f'({time.time()-t0:.0f}s)', flush=True)
        out.update({'_w': w, '_w0': w0, '_rho': rho})
        return out
    if only is not None:
        return fit_candidate(*only)
    tasks = [(gamma, C) for gamma in SPARSE_PROTOCOL['gamma_grid']
             for C in SPARSE_PROTOCOL['C_grid']
             if not (gamma == 1.0 and C == 1.0)]
    # Start the slow high-regularization-strength candidates first so each
    # seed remains within batch-time limits; restore protocol order afterward.
    tasks.sort(reverse=True)
    candidates = Parallel(n_jobs=6, prefer='threads', verbose=5)(
        delayed(fit_candidate)(gamma, C) for gamma, C in tasks)
    candidates.sort(key=lambda c: (c['gamma'], c['C']))
    feasible = [c for c in candidates
        if c['val']['AUC'] >= dense_val['AUC'] - 0.005
        and c['val']['G_mean'] >= dense_val['G_mean'] - 0.02]
    pool = feasible if feasible else candidates
    if feasible:
        chosen = min(pool, key=lambda c: (
            c['val_alert']['material_median'], c['n_effective'],
            -c['val']['AUC'], -c['val']['G_mean'], c['gamma'], c['C']))
    else:
        chosen = min(pool, key=lambda c: (
            -c['val']['AUC'], -c['val']['G_mean'],
            c['val_alert']['material_median'], c['n_effective'], c['gamma'], c['C']))
    w, w0 = chosen['_w'], chosen['_w0']
    pte = expit(w0 + Ate @ w)
    effective = np.abs(w) > 0.01
    sparse_out = {
        'val': chosen['val'], 'test': model_report(yte, pte),
        'val_alert': chosen['val_alert'],
        'test_alert': alert_audit(pte, Ate, w, w0),
        'n_nonzero': chosen['n_nonzero'], 'n_effective': chosen['n_effective'],
        'coverage_effective_median': float(np.median(coverage[effective])) if effective.any() else 0.0,
    }
    for c in candidates:
        c.pop('_w', None); c.pop('_w0', None); c.pop('_rho', None)
    def signatures(weights):
        return [';'.join(f'{int(keep[f])}:{int(antes[r, f])}' for f in range(len(keep)))
                for r in np.where(np.abs(weights) > 0.01)[0]]
    out = {'dataset': 'YelpChi', 'seed': seed, 'protocol': SPARSE_PROTOCOL,
           'dense_config': {'C': 1.0, 'R_cap': 2000},
           'dense': dense_out, 'sparse': sparse_out,
           'selected': {k: chosen[k] for k in ['C', 'gamma']},
           'fallback': not bool(feasible), 'n_feasible': len(feasible),
           'candidates': candidates,
           'dense_signatures': signatures(dw), 'sparse_signatures': signatures(w)}
    print(f"sparse Yelp seed {seed}: C={chosen['C']} gamma={chosen['gamma']} "
          f"AUC={sparse_out['test']['AUC']:.4f} dense={dense_out['test']['AUC']:.4f} "
          f"material={sparse_out['test_alert']['material_median']:.1f} "
          f"dense={dense_out['test_alert']['material_median']:.1f} "
          f"({time.time()-t0:.0f}s)", flush=True)
    return out


def sparse_merge():
    runs = [json.load(open(f'results/audit_sparse_yelp_seed{s}.json')) for s in SEEDS]
    def flatten(block):
        out = {k: block[k] for k in ['AUC', 'F1_macro', 'G_mean']}
        return out
    table = {}
    for model in ['dense', 'sparse']:
        table[model] = {}
        for split in ['val', 'test']:
            rows = [flatten(r[model][split]) for r in runs]
            table[model][split] = {k: [round(float(np.mean([x[k] for x in rows])), 6),
                round(float(np.std([x[k] for x in rows])), 6)] for k in rows[0]}
        for split in ['val_alert', 'test_alert']:
            keys = [k for k in runs[0][model][split] if k != 'n_alerts']
            table[model][split] = {k: [round(float(np.mean([r[model][split][k] for r in runs])), 6),
                round(float(np.std([r[model][split][k] for r in runs])), 6)] for k in keys}
        for key in ['n_nonzero', 'n_effective', 'coverage_effective_median']:
            vals = [r[model][key] for r in runs]
            table[model][key] = [round(float(np.mean(vals)), 6), round(float(np.std(vals)), 6)]
    stability = {}
    for model in ['dense', 'sparse']:
        sets = [set(r[f'{model}_signatures']) for r in runs]
        vals = []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                vals.append(len(sets[i] & sets[j]) / max(len(sets[i] | sets[j]), 1))
        stability[model] = [round(float(np.mean(vals)), 6), round(float(np.std(vals)), 6)]
    out = {'dataset': 'YelpChi', 'seeds': SEEDS, 'protocol': SPARSE_PROTOCOL,
           'selected': [r['selected'] for r in runs],
           'fallback': [r['fallback'] for r in runs], 'table': table,
           'effective_signature_stability': stability}
    json.dump(out, open('results/audit_sparse_yelp.json', 'w'), indent=2, ensure_ascii=False)
    print(json.dumps({'selected': out['selected'], 'table': table,
                      'effective_signature_stability': stability}, indent=2))
    print('saved -> results/audit_sparse_yelp.json')


if __name__ == '__main__':
    arg = sys.argv[1]
    if arg == 'merge':
        merge()
    elif arg == 'mechanism':
        relation_mechanism()
    elif arg == 'sparse':
        seed = int(sys.argv[2])
        json.dump(sparse_seed(seed), open(f'results/audit_sparse_yelp_seed{seed}.json', 'w'), indent=2)
        print(f'saved -> results/audit_sparse_yelp_seed{seed}.json')
    elif arg == 'sparse_one':
        sparse_seed(int(sys.argv[2]), only=(float(sys.argv[3]), float(sys.argv[4])))
        print('saved -> results/audit_sparse_candidates')
    elif arg == 'sparse_merge':
        sparse_merge()
    else:
        seed = int(arg)
        json.dump(run_seed(seed), open(f'results/abl_seed{seed}.json', 'w'), indent=2)
        print(f'saved -> results/abl_seed{seed}.json')
