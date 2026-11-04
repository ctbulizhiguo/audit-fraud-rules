# -*- coding: utf-8 -*-
"""
Interpretable baselines: rule-base interpretability evidence under the FORMAL protocol.
YelpChi, stratified 40/20/40, k16 interpretable input, C=1.0, R_cap=2000
(the configuration selected on validation in all five seeds, see formal2).

Usage:
  python interpretability.py full 42      -> top-rule table + alert decompositions
  python interpretability.py stability    -> top-20 rule overlap across the 5 seeds
  python interpretability.py sweep <R>    -> val/test AUC for rule cap R (seed 42)
"""
import csv, json, sys, os
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from scipy.stats import pointbiserialr
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SEEDS = [42, 7, 123, 2024, 555]
LING = ['low', 'mid', 'high']
REL = [('net_rur', 'RUR'), ('net_rtr', 'RTR'), ('net_rsr', 'RSR')]

m = sio.loadmat('data/YelpChi.mat')
X = m['features'].toarray().astype(np.float64)
y = m['label'].ravel().astype(int)
rels = {r: m[r].tocsr() for r, _ in REL}
DEG = {}
for name, A in rels.items():
    deg = np.asarray(A.sum(axis=1)).ravel()
    DEG[name] = (np.log1p(deg), sp.diags(1.0 / np.where(deg > 0, deg, 1.0)), A)

def feature_names(top8, top4):
    """Names of the 23-dim enriched input, in column order."""
    names = [f'x{j + 1}' for j in top8]
    for _, tag in REL:
        names.append(f'deg_{tag}')
        names.extend([f'{tag}(x{j + 1})' for j in top4])
    return names

def build_XG(top8, top4):
    feats = []
    for name, _ in REL:
        logdeg, Dinv, A = DEG[name]
        feats.append(logdeg)
        NB = Dinv @ A @ X[:, top4]
        feats.extend([NB[:, j] for j in range(4)])
    return np.column_stack([X[:, top8]] + feats)

def split_seed(seed):
    idx = np.arange(len(y))
    trv, te = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=1 / 3, stratify=y[trv], random_state=seed)
    cor0 = np.array([abs(pointbiserialr(y[tr], X[tr, f])[0]) for f in range(X.shape[1])])
    top8 = np.argsort(-cor0)[:8]; top4 = np.argsort(-cor0)[:4]
    XG = build_XG(top8, top4)
    cg = np.array([abs(pointbiserialr(y[tr], XG[tr, f])[0]) for f in range(XG.shape[1])])
    keep = np.argsort(-cg)[:16]
    return tr, va, te, top8, top4, XG, keep

# ---------- FIS machinery (same as experiment_formal2, plus rule stats) ----------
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
        c = cells.setdefault(t, [0.0, 0.0]); c[yv[i]] += float(s_all[i])
    cl = sorted(cells.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))[:R_cap]
    antes = np.array([list(t) for t, _ in cl])
    stats = [{'s0': sv[0], 's1': sv[1]} for _, sv in cl]
    return antes, stats

def dense(V, antes, centers, sigmas):
    F = V.shape[1]; fidx = np.arange(F)
    A = np.empty((len(V), len(antes)))
    for r in range(len(antes)):
        a = antes[r]
        z = (V - centers[fidx, a]) / sigmas[fidx, a]
        A[:, r] = np.exp(-0.5 * (z ** 2).mean(axis=1))
    return A

def fit_full(seed, C=1.0, R_cap=2000):
    tr, va, te, top8, top4, XG, keep = split_seed(seed)
    names = feature_names(top8, top4)
    knames = [names[j] for j in keep]
    Xtr, ytr = XG[tr][:, keep], y[tr]
    centers, sigmas = fit_mfs(Xtr, seed=seed)
    antes, stats = build_rules(Xtr, ytr, centers, sigmas, R_cap)
    Atr = dense(Xtr, antes, centers, sigmas)
    cal = LogisticRegression(class_weight='balanced', max_iter=3000, C=C)
    cal.fit(Atr, ytr)
    return dict(tr=tr, va=va, te=te, XG=XG, keep=keep, knames=knames,
                centers=centers, sigmas=sigmas, antes=antes, stats=stats,
                Atr=Atr, cal=cal)

def cmd_full(seed):
    d = fit_full(seed)
    cal, antes, stats, knames = d['cal'], d['antes'], d['stats'], d['knames']
    w = cal.coef_[0]; w0 = float(cal.intercept_[0])
    ntr = len(d['tr'])

    rules = []
    mean_fire = d['Atr'].mean(axis=0)
    # modal term per feature over the training split (for display compression)
    mem_tr = np.exp(-0.5 * ((d['XG'][d['tr']][:, d['keep']][:, :, None]
                             - d['centers'][None]) / d['sigmas'][None]) ** 2)
    modal = np.bincount(mem_tr.argmax(axis=2).ravel(),
                        minlength=len(knames) * 3).reshape(len(knames), 3).argmax(axis=1)
    # per-feature modal term, computed correctly per column
    ante_tr = mem_tr.argmax(axis=2)
    modal = np.array([np.bincount(ante_tr[:, f], minlength=3).argmax()
                      for f in range(len(knames))])

    def display_ante(avec):
        shown = [f'{knames[f]} is {LING[avec[f]]}'
                 for f in range(len(knames)) if avec[f] != modal[f]]
        return ' AND '.join(shown) if shown else '(all terms at their typical level)'

    for r in range(len(antes)):
        s0, s1 = stats[r]['s0'], stats[r]['s1']
        tot = s0 + s1
        conds = ' AND '.join(f'{knames[f]} is {LING[antes[r][f]]}' for f in range(len(knames)))
        rules.append({'idx': r, 'rule': f'IF {conds} THEN ML={s1 / tot:.2f}',
                      'rule_short': f'IF {display_ante(antes[r])} THEN ML={s1 / tot:.2f}',
                      'consequent': round(s1 / tot, 3),
                      'confidence': round(abs(s1 - s0) / tot, 3),
                      'strength': round(tot, 1), 'coverage': round(tot / ntr, 4),
                      'mean_firing': round(float(mean_fire[r]), 5),
                      'importance': round(float(abs(w[r]) * mean_fire[r]), 5),
                      'w': round(float(w[r]), 4)})
    by_strength = sorted(rules, key=lambda r: -r['strength'])
    by_weight = sorted(rules, key=lambda r: -abs(r['w']))
    by_importance = sorted(rules, key=lambda r: -r['importance'])

    # ---- alert decompositions on the test split ----
    Xte, yte = d['XG'][d['te']][:, d['keep']], y[d['te']]
    Ate = dense(Xte, antes, d['centers'], d['sigmas'])
    logit = w0 + Ate @ w
    prob = 1 / (1 + np.exp(-logit))
    contrib = Ate * w  # (n, R) per-rule logit contributions

    def decompose(i, tag):
        order = np.argsort(-contrib[i])
        pos = [j for j in order if contrib[i][j] > 1e-3][:5]
        neg = [j for j in order[::-1] if contrib[i][j] < -1e-3][:3]
        def entry(j):
            r = rules[j]
            return {'rule': r['rule_short'], 'rule_full': r['rule'],
                    'w': r['w'], 'firing': round(float(Ate[i, j]), 4),
                    'contrib': round(float(contrib[i][j]), 4)}
        return {'tag': tag, 'test_row': int(d['te'][i]), 'true_label': int(yte[i]),
                'prob': round(float(prob[i]), 4), 'logit': round(float(logit[i]), 4),
                'bias_w0': round(w0, 4),
                'top_positive': [entry(j) for j in pos],
                'top_negative': [entry(j) for j in neg]}

    cand_tp = np.where((yte == 1))[0]
    cand_tn = np.where((yte == 0))[0]
    i_tp = cand_tp[np.argmax(prob[cand_tp])]                    # clearest fraud alert
    i_tn = cand_tn[np.argmin(prob[cand_tn])]                    # clearest benign
    border = np.argsort(np.abs(prob - 0.5))
    i_bd = border[0]                                            # most uncertain case
    cases = [decompose(i_tp, 'clear_fraud_alert'),
             decompose(i_tn, 'clear_benign'),
             decompose(i_bd, 'borderline')]

    # Distribution of the audit burden over all predicted fraud alerts.
    alert_rows = []
    for i in np.where(prob > 0.5)[0]:
        order = np.argsort(-contrib[i])
        pos = [j for j in order if contrib[i][j] > 1e-3][:5]
        neg = [j for j in order[::-1] if contrib[i][j] < -1e-3][:3]
        shown = pos + neg
        residual = logit[i] - w0 - contrib[i, shown].sum()
        abs_c = np.abs(contrib[i])
        top8 = np.sort(abs_c)[-8:].sum() / max(abs_c.sum(), 1e-12)
        n_material = int((abs_c > 0.01).sum())
        random8_material = min(8, n_material) / max(n_material, 1)
        alert_rows.append([n_material, top8, abs(residual), random8_material])
    alert_rows = np.asarray(alert_rows, dtype=float)

    def distribution(values, digits=4, include_mean=False):
        out = {'median': round(float(np.median(values)), digits),
               'q25': round(float(np.quantile(values, 0.25)), digits),
               'q75': round(float(np.quantile(values, 0.75)), digits),
               'max': round(float(np.max(values)), digits)}
        if include_mean:
            out['mean'] = round(float(np.mean(values)), digits)
        return out

    alert_audit = {
        'definition': 'test cases with probability > 0.5; material rules have |contribution| > 0.01 logit; top-8 mass uses absolute contributions; random-8 material expectation is min(8,m)/m; residual follows the five-positive/three-negative display plus bias',
        'n_alerts': int(len(alert_rows)),
        'material_rules_per_alert': distribution(alert_rows[:, 0]),
        'top8_absolute_contribution_mass': distribution(alert_rows[:, 1]),
        'absolute_residual_logit': distribution(alert_rows[:, 2]),
        'random8_all_rules_expected_mass': round(8 / len(rules), 4),
        'random8_material_expected_mass': distribution(alert_rows[:, 3]),
    }

    # rule-base profile: how many rules matter, fraud-rule semantics
    # (same counting logic as cmd_stability: exact term index on graph features)
    used = [r for r in rules if abs(r['w']) > 0.01]
    fraud_idx = [i for i, st in enumerate(stats)
                 if st['s1'] / (st['s0'] + st['s1']) > 0.6
                 and abs(st['s1'] - st['s0']) / (st['s0'] + st['s1']) > 0.3]
    n_graph_high = 0
    for i in fraud_idx:
        for f in range(len(knames)):
            is_graph = ('(' in knames[f]) or knames[f].startswith('deg_')
            if is_graph and antes[i][f] == 2:
                n_graph_high += 1
                break
    profile = {'n_rules_total': len(rules), 'n_rules_used_w>0.01': len(used),
               'n_confident_fraud_rules': len(fraud_idx),
               'n_fraud_rules_with_high_graph_term': n_graph_high}

    # Reference baselines for rule coverage, display length, and redundancy.
    coverage = np.array([(st['s0'] + st['s1']) / ntr for st in stats])
    atypical = (antes != modal[None, :]).sum(axis=1)
    top100_idx = [r['idx'] for r in by_importance[:100]]

    def antecedent_jaccard(a, b):
        intersection = int(np.sum(antes[a] == antes[b]))
        return intersection / (2 * len(knames) - intersection)

    top100_jaccard = [antecedent_jaccard(a, b)
                      for pos, a in enumerate(top100_idx)
                      for b in top100_idx[pos + 1:]]
    rng = np.random.default_rng(20261104)
    left = rng.integers(0, len(rules), size=100000)
    right = rng.integers(0, len(rules), size=100000)
    different = left != right
    left, right = left[different], right[different]
    random_jaccard = [antecedent_jaccard(a, b) for a, b in zip(left, right)]
    rule_audit = {
        'coverage_all': distribution(coverage, 6, True),
        'coverage_confident_fraud': distribution(coverage[fraud_idx], 6, True),
        'atypical_terms_all': distribution(atypical, 4, True),
        'atypical_terms_top10': distribution(atypical[top100_idx[:10]], 4, True),
        'top10_with_RUR_x23_low': sum(
            'RUR(x23) is low' in rules[i]['rule_short'] for i in top100_idx[:10]),
        'top100_with_RUR_x23_low': sum(
            'RUR(x23) is low' in rules[i]['rule_short'] for i in top100_idx),
        'top100_distinct_full_antecedents': len({
            tuple(antes[i]) for i in top100_idx}),
        'top100_pairwise_full_antecedent_jaccard': distribution(
            top100_jaccard, 6, True),
        'random_pair_full_antecedent_jaccard': distribution(
            random_jaccard, 6, True),
        'random_pair_draws': len(random_jaccard),
        'random_pair_seed': 20261104,
    }

    auc = roc_auc_score(yte, prob)
    out = {'seed': seed, 'protocol': 'YelpChi 40/20/40, k16, C=1.0, R=2000',
           'test_AUC': round(float(auc), 4), 'k16_features': knames,
           'rule_profile': profile, 'alert_audit': alert_audit,
           'rule_audit_baselines': rule_audit,
           'top_rules_by_importance': by_importance[:15],
           'top_rules_by_strength': by_strength[:15],
           'top_rules_by_head_weight': by_weight[:15],
           'cases': cases}
    json.dump(out, open('results/interpretability.json', 'w'), indent=2, ensure_ascii=False)
    os.makedirs('rules', exist_ok=True)
    rule_path = 'rules/fis_rules.csv' if seed == 42 else f'rules/fis_rules_seed{seed}.csv'
    with open(rule_path, 'w', newline='', encoding='utf-8') as f:
        fields = ['rule_index', 'rule_full', 'rule_atypical', 'consequent',
                  'confidence', 'strength', 'coverage', 'mean_firing',
                  'head_weight', 'effective_importance']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rules:
            writer.writerow({'rule_index': r['idx'], 'rule_full': r['rule'],
                             'rule_atypical': r['rule_short'],
                             'consequent': r['consequent'],
                             'confidence': r['confidence'],
                             'strength': r['strength'], 'coverage': r['coverage'],
                             'mean_firing': r['mean_firing'], 'head_weight': r['w'],
                             'effective_importance': r['importance']})
    print(f'seed {seed}: AUC={auc:.4f}, rules={len(rules)}, profile={profile}')
    print('top-8 by importance (|w| x mean firing):')
    for r in by_importance[:8]:
        print(f"  imp={r['importance']:.4f} w={r['w']:+.3f} fire={r['mean_firing']:.3f} conf={r['confidence']:.2f}")
        print(f"     {r['rule_short'][:130]}")
    print('saved -> results/interpretability.json')

def cmd_stability():
    tops = {}
    profiles = {}
    for seed in SEEDS:
        tr, va, te, top8, top4, XG, keep = split_seed(seed)
        names = feature_names(top8, top4)
        knames = [names[j] for j in keep]
        Xtr, ytr = XG[tr][:, keep], y[tr]
        centers, sigmas = fit_mfs(Xtr, seed=seed)
        antes, stats = build_rules(Xtr, ytr, centers, sigmas, 2000)
        mem = np.exp(-0.5 * ((Xtr[:, :, None] - centers[None]) / sigmas[None]) ** 2)
        ante_tr = mem.argmax(axis=2)
        modal = np.array([np.bincount(ante_tr[:, f], minlength=3).argmax()
                          for f in range(len(knames))])
        # term-level signatures of the top-20 rules: (feature, term) pairs
        # that deviate from the feature's typical level
        keyset = set()
        for t in antes[:20]:
            for f in range(len(knames)):
                if t[f] != modal[f]:
                    keyset.add((knames[f], int(t[f])))
        tops[seed] = keyset
        # fraud-rule semantics profile
        fraud = [i for i, st in enumerate(stats)
                 if st['s1'] / (st['s0'] + st['s1']) > 0.6
                 and abs(st['s1'] - st['s0']) / (st['s0'] + st['s1']) > 0.3]
        n_high_graph = 0
        for i in fraud:
            for f in range(len(knames)):
                is_graph = ('(' in knames[f]) or knames[f].startswith('deg_')
                if is_graph and antes[i][f] == 2:
                    n_high_graph += 1
                    break
        profiles[seed] = {'n_confident_fraud_rules': len(fraud),
                          'n_with_high_graph_term': n_high_graph,
                          'frac': round(n_high_graph / max(len(fraud), 1), 3)}
        print(f'seed {seed}: top-20 signature extracted, fraud-rule profile {profiles[seed]}')
    jac = np.zeros((len(SEEDS), len(SEEDS)))
    for i, a in enumerate(SEEDS):
        for j, b in enumerate(SEEDS):
            jac[i, j] = len(tops[a] & tops[b]) / max(len(tops[a] | tops[b]), 1)
    print('pairwise Jaccard of top-20 rule term signatures:')
    print(np.round(jac, 3))
    off = jac[np.triu_indices(len(SEEDS), 1)]
    print(f'mean off-diagonal Jaccard: {off.mean():.3f} (min {off.min():.3f}, max {off.max():.3f})')
    json.dump({'seeds': SEEDS, 'jaccard_terms': jac.round(3).tolist(),
               'mean_offdiag': round(float(off.mean()), 3),
               'min_offdiag': round(float(off.min()), 3),
               'fraud_rule_profiles': profiles},
              open('results/rule_stability.json', 'w'), indent=2)

def cmd_sweep(R_cap):
    seed = 42
    tr, va, te, top8, top4, XG, keep = split_seed(seed)
    Xtr, ytr = XG[tr][:, keep], y[tr]
    centers, sigmas = fit_mfs(Xtr, seed=seed)
    antes, stats = build_rules(Xtr, ytr, centers, sigmas, R_cap)
    cal = LogisticRegression(class_weight='balanced', max_iter=3000, C=1.0)
    cal.fit(dense(Xtr, antes, centers, sigmas), ytr)
    pv = cal.predict_proba(dense(XG[va][:, keep], antes, centers, sigmas))[:, 1]
    pt = cal.predict_proba(dense(XG[te][:, keep], antes, centers, sigmas))[:, 1]
    rec = {'R_cap': R_cap, 'n_rules': len(antes),
           'val_AUC': round(float(roc_auc_score(y[va], pv)), 4),
           'test_AUC': round(float(roc_auc_score(y[te], pt)), 4)}
    path = 'results/rule_sweep.json'
    arr = json.load(open(path)) if os.path.exists(path) else []
    arr = [a for a in arr if a['R_cap'] != R_cap] + [rec]
    arr.sort(key=lambda a: a['R_cap'])
    json.dump(arr, open(path, 'w'), indent=2)
    print(rec)

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'full':
        cmd_full(int(sys.argv[2]))
    elif cmd == 'stability':
        cmd_stability()
    elif cmd == 'sweep':
        cmd_sweep(int(sys.argv[2]))
