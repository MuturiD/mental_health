"""
a03_stats_and_sensitivity.py - examiner corrections 6 and 9.

(1) Re-analyses the six McNemar tests from the saved discordant counts: exact binomial
    and continuity-corrected chi-square p-values, Holm adjustment across the six tests,
    paired accuracy differences with 95% CIs and discordant-pair odds ratios.
(2) Full sensitivity analysis of the weighted decision matrix: one-at-a-time weight
    sweeps with rank-reversal thresholds, named scenarios, and a Monte Carlo of random
    weight vectors (uniform on the simplex).

Usage: py a03_stats_and_sensitivity.py <results_tables_dir> <out_dir>
"""
import sys, json
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2, norm

TAB, OUT = sys.argv[1:3]
N = 3001  # benchmark test split, paired across all four models
res = {}

# ------------------------------------------------------------------ McNemar
mc = pd.read_csv(f'{TAB}/02_mcnemar_tests.csv')
rows = []
for _, r in mc.iterrows():
    b, c = int(r['n_a_correct_b_wrong']), int(r['n_b_correct_a_wrong'])
    chi_cc = (abs(b - c) - 1) ** 2 / (b + c)
    p_cc = 1 - chi2.cdf(chi_cc, 1)
    p_exact = binomtest(b, b + c, 0.5).pvalue
    diff = (c - b) / N  # accuracy(B) - accuracy(A)
    se = np.sqrt((b + c) - (b - c) ** 2 / N) / N
    rows.append(dict(model_a=r['model_a'], model_b=r['model_b'], n=N, b_A_right_B_wrong=b, c_B_right_A_wrong=c,
                     discordant=b + c, chi2_cc=round(chi_cc, 3), p_cc=p_cc, p_exact=p_exact,
                     acc_diff_B_minus_A=round(diff, 4), ci_low=round(diff - 1.96 * se, 4), ci_high=round(diff + 1.96 * se, 4),
                     odds_ratio_c_over_b=round(c / b, 2)))
df = pd.DataFrame(rows)
# Holm step-down on exact p-values
order = np.argsort(df['p_exact'].values)
m = len(df); adj = np.zeros(m); running = 0
for rank, i in enumerate(order):
    running = max(running, (m - rank) * df['p_exact'].values[i])
    adj[i] = min(1, running)
df['p_exact_holm'] = adj
df['significant_holm_0.05'] = df['p_exact_holm'] < 0.05
for c in ('p_cc', 'p_exact', 'p_exact_holm'):
    df[c] = df[c].round(4)
df.to_csv(f'{OUT}/a03_mcnemar_holm.csv', index=False)
res['mcnemar'] = df.to_dict('records')

# ------------------------------------------------------------------ decision matrix
crit = ['Macro F1', 'Domain relevance', 'Stability', 'Literature', 'Efficiency', 'Overlap']
W0 = np.array([0.30, 0.25, 0.15, 0.15, 0.10, 0.05])
S = {  # Table 4.7 scores (0-10)
    'BERT-base':       [7.9, 2.0, 9.5, 9.5, 9.4, 1.0],
    'RoBERTa-base':    [8.1, 3.0, 8.9, 9.0, 9.5, 1.0],
    'MentalBERT':      [8.0, 9.5, 6.0, 6.5, 9.4, 9.5],
    'DeBERTa-v3-base': [8.1, 3.0, 8.1, 5.5, 5.0, 1.0],
}
models = list(S); M = np.array([S[k] for k in models])

def rank(w):
    t = M @ (w / w.sum())
    return t, models[int(np.argmax(t))]

scen = {}
def add(name, w):
    t, best = rank(np.array(w, dtype=float))
    scen[name] = {'weights': [round(x, 3) for x in np.array(w) / sum(w)], 'totals': dict(zip(models, np.round(t, 3))), 'winner': best}

add('S0 original (6 criteria)', W0)
add('S1 overlap removed, renormalised', [0.30, 0.25, 0.15, 0.15, 0.10, 0])
add('S2 overlap merged into domain (5 criteria)', [0.30, 0.30, 0.15, 0.15, 0.10, 0])
add('S3 equal weights, 5 criteria (no overlap)', [1, 1, 1, 1, 1, 0])
add('S4 empirical only (Macro F1)', [1, 0, 0, 0, 0, 0])
add('S5 empirical + stability + efficiency', [0.30, 0, 0.15, 0, 0.10, 0])
add('S6 domain halved, no overlap', [0.30, 0.125, 0.15, 0.15, 0.10, 0])
add('S7 Macro F1 0.50, no overlap', [0.50, 0.15, 0.10, 0.15, 0.10, 0])
# exact Macro F1 instead of the 1-decimal rounding (examiner note)
exact_f1 = {'BERT-base': 7.880, 'RoBERTa-base': 8.087, 'MentalBERT': 7.973, 'DeBERTa-v3-base': 8.072}
M_exact = M.copy(); M_exact[:, 0] = [exact_f1[k] for k in models]
t = M_exact @ np.array([1, 0, 0, 0, 0, 0.0])
scen['S4b empirical only, unrounded Macro F1'] = {'totals': dict(zip(models, np.round(t, 3))), 'winner': models[int(np.argmax(t))]}
res['scenarios'] = scen

# ---------------- REVISED matrix (Chapter 4): overlap criterion removed (it double-counts domain
# relevance and rewards possible contamination), unrounded Macro F1, remaining weights renormalised.
Mr = M_exact[:, :5]
base = np.array([0.30, 0.25, 0.15, 0.15, 0.10]); base = base / base.sum()
def rank5(w):
    t = Mr @ (w / w.sum()); return t, models[int(np.argmax(t))]
t_rev, best_rev = rank5(base)
res['revised_matrix'] = {'weights': dict(zip(crit[:5], base.round(4))), 'totals': dict(zip(models, t_rev.round(3))), 'winner': best_rev}
sweep = {}
for j in range(5):
    out = []
    for wj in np.round(np.arange(0, 1.0001, 0.0025), 4):
        w = base.copy(); others = [k for k in range(5) if k != j]
        w[others] = base[others] / base[others].sum() * (1 - wj); w[j] = wj
        out.append((float(wj), rank5(w)[1]))
    changes = [(out[i][0], out[i - 1][1], out[i][1]) for i in range(1, len(out)) if out[i][1] != out[i - 1][1]]
    sweep[crit[j]] = {'base_weight': round(float(base[j]), 4), 'rank1_changes_at': changes}
res['one_at_a_time_sweep_revised'] = sweep

rng = np.random.default_rng(42)
Wr = rng.dirichlet(np.ones(5), 100000)
T = Mr @ Wr.T
wins = pd.Series(np.array(models)[T.argmax(0)]).value_counts(normalize=True).round(4).to_dict()
res['monte_carlo_uniform_revised'] = wins
keep = (Wr[:, 0] >= 0.25) & (Wr.min(1) >= 0.05)
T2 = Mr @ Wr[keep].T
res['monte_carlo_constrained_revised'] = {'rule': 'Macro F1 weight >= 0.25 and every weight >= 0.05', 'n': int(keep.sum()),
    'wins': pd.Series(np.array(models)[T2.argmax(0)]).value_counts(normalize=True).round(4).to_dict()}
dom = Wr[keep][:, 1]; win_mb = np.array(models)[T2.argmax(0)] == 'MentalBERT'
res['monte_carlo_constrained_revised']['MentalBERT_win_rate_by_domain_weight'] = {
    f'{lo:.2f}-{hi:.2f}': round(float(win_mb[(dom >= lo) & (dom < hi)].mean()), 3) if ((dom >= lo) & (dom < hi)).any() else None
    for lo, hi in [(0.05, 0.10), (0.10, 0.15), (0.15, 0.20), (0.20, 0.25), (0.25, 0.35), (0.35, 0.70)]}
json.dump(res, open(f'{OUT}/a03_stats_sensitivity.json', 'w'), indent=2, default=str)
print(df.to_string(index=False))
for k, v in scen.items():
    print(k, v['winner'], v['totals'])
print(res['revised_matrix']); print(json.dumps(sweep, default=str)); print(wins); print(res['monte_carlo_constrained_revised'])
