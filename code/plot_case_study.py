# -*- coding: utf-8 -*-
"""Paired dense/sparse alert decompositions for the frozen audit cases."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.executable).parent.parent.parent))
from daimon_runtime import setup_plot
setup_plot()

import json
import numpy as np
import matplotlib.pyplot as plt

with open('results/audit_cases.json', encoding='utf-8') as f:
    cases = json.load(f)['datasets']['yelp']['cases']

fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
for col, case in enumerate(cases):
    for row, model in enumerate(['dense', 'sparse']):
        ax = axes[row, col]
        block = case[model]
        pos = block['top_positive'][:5]
        neg = block['top_negative'][:3]
        entries = ([(f'K{i + 1}', e['contribution'], e['firing'])
                    for i, e in enumerate(pos)]
                   + [(f'K{i + len(pos) + 1}', e['contribution'], e['firing'])
                      for i, e in enumerate(neg)]
                   + [('bias $w_0$', block['bias'], None),
                      ('residual', block['residual'], None)])
        labels = [e[0] for e in entries]
        vals = [e[1] for e in entries]
        fires = [e[2] for e in entries]
        colors = []
        for lab, value in zip(labels, vals):
            if lab in ['bias $w_0$', 'residual']:
                colors.append('#888888')
            else:
                colors.append('#4878A8' if value > 0 else '#C08050')
        ypos = np.arange(len(entries))[::-1]
        ax.barh(ypos, vals, color=colors, height=0.62)
        for yp, value, firing in zip(ypos, vals, fires):
            txt = f'{value:+.2f}' + (f'  (fire {firing:.2f})' if firing is not None else '')
            ax.text(value + (0.04 if value >= 0 else -0.04), yp, txt,
                    va='center', ha='left' if value >= 0 else 'right', fontsize=7)
        ax.set_yticks(ypos, labels, fontsize=8)
        ax.axvline(0, color='k', lw=0.8)
        if row == 1:
            ax.set_xlabel(r'logit contribution  $w_r\,a_r(x)$', fontsize=9)
        case_name = 'typical alert' if case['tag'] == 'typical_alert' else 'borderline alert'
        ax.set_title(f'{model}: YelpChi {case_name}, $p={block["probability"]:.3f}$',
                     fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
        lo, hi = min(vals + [0]), max(vals)
        span = max(hi - lo, 0.5)
        ax.set_xlim(lo - 0.40 * span, hi + 0.34 * span)

fig.tight_layout()
fig.savefig('results/fig_alert_decomposition.pdf', bbox_inches='tight')
fig.savefig('results/fig_alert_decomposition.png', dpi=200, bbox_inches='tight')
print('saved -> results/fig_alert_decomposition.pdf')
