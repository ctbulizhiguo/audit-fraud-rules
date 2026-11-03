# -*- coding: utf-8 -*-
"""
W6 GNN baselines (pure PyTorch, no DGL/PyG dependency):
  - GCN on homo graph
  - R-GCN on the 3 fraud relations (net_rur/rtr/rsr)
  - GraphSAGE(mean) on homo graph
Same formal protocol as experiment_formal2.py: stratified 40/20/40, 5 seeds.
Full-batch training, class-weighted CE. Raw 32-dim features (standard for
YelpChi GNN baselines).
Usage: python gnn_baselines.py <seed|merge>
"""
import json, sys, time
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, recall_score

SEEDS = [42, 7, 123, 2024, 555]

m = sio.loadmat('data/Amazon.mat')
X = m['features'].toarray().astype(np.float32)
y = m['label'].ravel().astype(np.int64)
N = len(y)

def norm_adj(A):
    A = (A + sp.identity(N, format='csc')).tocoo()
    deg = np.asarray(A.sum(axis=1)).ravel()
    dinv = 1.0 / np.sqrt(np.where(deg > 0, deg, 1.0))
    rows, cols = A.row, A.col
    vals = dinv[rows] * A.data * dinv[cols]
    i = torch.from_numpy(np.vstack([rows, cols]).astype(np.int64))
    return torch.sparse_coo_tensor(i, torch.from_numpy(vals.astype(np.float32)), (N, N)).coalesce()

ADJ = {'homo': norm_adj(m['homo'].tocsr())}
for r in ['net_upu', 'net_usu', 'net_uvu']:
    ADJ[r] = norm_adj(m[r].tocsr())

Xt = torch.from_numpy(X)
# feature standardization using train stats happens per-seed inside run_seed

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

def metrics(yt, p, thr=0.5):
    pred = (p > thr).astype(int)
    return (roc_auc_score(yt, p),
            f1_score(yt, pred, average='macro'),
            float(np.sqrt(recall_score(yt, pred, pos_label=1) * recall_score(yt, pred, pos_label=0))))

def train_model(model, adjs, x, ytr_t, tr_idx, va_idx, epochs=120, lr=0.01, wd=5e-4):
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
    torch.manual_seed(seed); np.random.seed(seed)
    idx = np.arange(N)
    trv, te = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=1/3, stratify=y[trv], random_state=seed)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    x = torch.from_numpy(((X - mu) / sd).astype(np.float32))
    ytr_t = torch.from_numpy(y[tr])
    out = {}
    specs = [('GCN', GCN(X.shape[1]), ADJ['homo']),
             ('R-GCN', RGCN(X.shape[1]), ADJ),
             ('GraphSAGE', SAGE(X.shape[1]), ADJ['homo'])]
    for name, model, adjs in specs:
        model = train_model(model, adjs, x, ytr_t, tr, va)
        model.eval()
        with torch.no_grad():
            pt = Fn.softmax(model(x, adjs)[te], dim=1)[:, 1].numpy()
        out[name] = metrics(y[te], pt)
        print(f'  seed {seed} {name}: AUC {out[name][0]:.4f}', flush=True)
    print(f'seed {seed} done in {time.time()-t0:.0f}s', flush=True)
    return out

def merge():
    runs = [json.load(open(f'results/gnn_amazon_seed{s}.json')) for s in SEEDS]
    table = {}
    for k in runs[0]:
        arr = np.array([r[k] for r in runs])
        table[k] = {'AUC': [round(arr[:, 0].mean(), 4), round(arr[:, 0].std(), 4)],
                    'F1_macro': [round(arr[:, 1].mean(), 4), round(arr[:, 1].std(), 4)],
                    'G_mean': [round(arr[:, 2].mean(), 4), round(arr[:, 2].std(), 4)]}
        print(f"{k:12s} AUC {arr[:,0].mean():.4f}±{arr[:,0].std():.4f}  "
              f"F1 {arr[:,1].mean():.4f}±{arr[:,1].std():.4f}  G {arr[:,2].mean():.4f}±{arr[:,2].std():.4f}")
    json.dump({'protocol': 'same splits as formal_main_table; pure-torch full-batch, early stop on val AUC',
               'seeds': SEEDS, 'table': table},
              open('results/gnn_amazon_baselines.json', 'w'), indent=2, ensure_ascii=False)
    print('saved -> results/gnn_amazon_baselines.json')

if __name__ == '__main__':
    arg = sys.argv[1]
    if arg == 'merge':
        merge()
    else:
        seed = int(arg)
        json.dump(run_seed(seed), open(f'results/gnn_amazon_seed{seed}.json', 'w'), indent=2)
        print(f'saved -> results/gnn_amazon_seed{seed}.json')
