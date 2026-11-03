# -*- coding: utf-8 -*-
"""Waterfall-style per-rule contribution figure for the alert-decomposition case study."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.executable).parent.parent.parent))
from daimon_runtime import setup_plot
setup_plot()

import json
import numpy as np
import matplotlib.pyplot as plt

d = json.load(open('results/ins_interpretability.json'))
fraud = d['cases'][0]
border = d['cases'][2]

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4))

for ax, case, title in [
    (axes[0], fraud, '(a) Clear fraud alert: posterior 0.996'),
    (axes[1], border, '(b) Borderline case: posterior 0.500'),
]:
    pos = case['top_positive'][:5]
    neg = case['top_negative'][:3]
    entries = ([('K%d' % (i + 1), e['contrib'], e['firing']) for i, e in enumerate(pos)]
               + [('K%d' % (i + len(pos) + 1), e['contrib'], e['firing']) for i, e in enumerate(neg)]
               + [('bias $w_0$', case['bias_w0'], None)])
    labels = [e[0] for e in entries]
    vals = [e[1] for e in entries]
    fires = [e[2] for e in entries]
    colors = ['#4878A8' if v > 0 and lab != 'bias $w_0$' else
              ('#C08050' if lab != 'bias $w_0$' else '#888888')
              for lab, v in zip(labels, vals)]
    ypos = np.arange(len(entries))[::-1]
    ax.barh(ypos, vals, color=colors, height=0.62)
    for yp, v, f in zip(ypos, vals, fires):
        txt = f'{v:+.2f}' + (f'  (fire {f:.2f})' if f is not None else '')
        ax.text(v + (0.06 if v >= 0 else -0.06), yp, txt,
                va='center', ha='left' if v >= 0 else 'right', fontsize=8)
    ax.set_yticks(ypos, labels, fontsize=9)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_xlabel('logit contribution  $w_r\\, a_r(x)$', fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    lo, hi = min(vals + [0]), max(vals)
    ax.set_xlim(lo - 0.75, hi + 1.05)

fig.suptitle('')
fig.tight_layout()
fig.savefig('results/fig_alert_decomposition.pdf', bbox_inches='tight')
fig.savefig('results/fig_alert_decomposition.png', dpi=200, bbox_inches='tight')
print('saved -> results/fig_alert_decomposition.pdf')
