"""Compare the numbers quoted in the paper with the CSV files in this repository.
Standard library only, a few seconds, nothing is rerun or overwritten."""
import csv
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def rows(name):
    with (ROOT/name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def check(where, claim, found, expected):
    ok = found == expected
    print('ok  ' if ok else 'FAIL', f'{where:<20}', claim, '' if ok else f'(found {found}, paper {expected})')
    return ok

def total(table, column):
    return sum(int(r[column]) for r in table)

results = []
def claim(*args):
    results.append(check(*args))

# Costs: Figure 2, Section 4.1, Appendix B.1
costs = {int(r['L']): r for r in rows('circuits/results/costs.csv')}
B = {L: int(r['stack_budget']) for L, r in costs.items()}
C = {L: int(r['scaled_power_cost']) for L, r in costs.items()}
low = {L: int(r['paid_gate_lower']) for L, r in costs.items()}
claim('Figure 2', 'B_12 and C_12', (B[12], C[12]), (11748, 12361))
claim('Figure 2', 'first L with B_L < C_L', min(L for L in B if B[L] < C[L]), 12)
claim('Section 4.1', 'gate lower bound and budget at L = 22', (low[22], B[22]), (49931, 40018))
claim('Appendix B.1', 'C_L - B_L for L = 9,...,12', [C[L]-B[L] for L in range(9, 13)], [-5336, -5489, -4146, 613])
claim('Appendix B.1', 'first L with lower bound > B_L', min(L for L in B if low[L] > B[L]), 22)

# Accuracy of the construction: Section 4.1, Appendix B.2
accuracy = rows('circuits/results/accuracy.csv')
base = accuracy[::2]
claim('Section 4.1', 'pairs (L,p) tested, failures',
      (total(base, 'points'), total(base, 'fail_S_over_F')+total(base, 'fail_g_over_S')), (645, 0))
claim('Appendix B.2', 'largest |S/F-1| and |g/S-1|',
      (f"{max(Decimal(r['max_rel_S_over_F']) for r in base):.2E}", max(Decimal(r['max_rel_g_over_S']) for r in base)),
      ('1.47E-43', Decimal('0.0025')))
claim('Appendix B.2', 'unchanged with 60 extra digits',
      all(a['max_rel_S_over_F'] == b['max_rel_S_over_F'] for a, b in zip(base, accuracy[1::2])), True)

# Finite precision: Table 3, Appendix B.3
binary = {int(r['n']): r for r in rows('circuits/results/binary64.csv')}
for label, tag, expected in [('stack at 100 digits', 'high', (0, 0, 0)), ('round only F_n(p)', 'target64', (0, 0, 1865)),
                             ('round weights only', 'weights64', (129, 0, 2064)), ('full binary64 stack', 'all64', (128, 115, 2166))]:
    key = 'fail_'+tag
    claim('Table 3', label, (int(binary[256][key]), int(binary[1024][key]), total(binary.values(), key)), expected)
claim('Appendix B.3', 'first n with a binary64 failure', min(n for n, r in binary.items() if int(r['fail_all64'])), 256)
finite = {int(r['L']): r['all_coefficients_finite'] for r in rows('circuits/results/coefficient_range.csv')}
claim('Appendix B.3', 'weights overflow binary64 for L >= 10', [L for L in finite if finite[L] == '0'], [10, 11, 12, 13])

# Reduced depth: Figure 9, Appendix B.4
depth = rows('circuits/results/depth.csv')
large = [r for r in depth if int(r['L']) >= 9]
claim('Figure 9', 'misses after removing two updates', [int(r['fail_drop2']) for r in large], [25, 23, 21, 21, 20])
claim('Appendix B.4', 'updates saved for L = 9,...,13', [int(r['saved']) for r in large], [1]*5)
claim('Appendix B.4', 'log2 n that needs every update', [int(r['log2_n']) for r in depth if r['saved'] == '0'], [24])
claim('Appendix B.4', 'sizes where half the updates fail', sum(int(r['fail_half']) > 0 for r in depth), 25)

# Fitted models: Table 2, Figures 3, 4 and 10, Section 4.2, Appendix B.5
runs = rows('surrogates/data/runs.csv')
summary = {(int(r['K']), r['model']): r for r in rows('surrogates/results/summary.csv')}
constructed = rows('surrogates/data/teacher_checks.csv')
poly = rows('surrogates/data/polynomial_precision.csv')
small = [r for r in rows('surrogates/data/subset_scores.csv') if int(r['K']) >= 2048]
mean = lambda values: sum(values)/len(values)
claim('Section 4.2', 'number of fits', len(runs), 840)
claim('Section 4.2', 'P(K) for K = 2,...,4096', [int(r['transformer_params']) for r in constructed], [89]*8+[109]*4)
claim('Section 4.2', 'fits and grid passes at K >= 128', (sum(int(r['K']) >= 128 for r in runs),
      sum(int(r['pass_grid']) for r in runs if int(r['K']) >= 128)), (420, 0))
claim('Section 4.2', 'largest Transformer error', f"{max(Decimal(r['max_rel']) for r in constructed):.2E}", '2.50E-5')
claim('Section 4.2', 'polynomial passes through K = 32',
      sum(int(r['pass_grid']) for r in runs if r['model'] == 'Polynomial' and int(r['K']) <= 32), 50)
claim('Section 4.2', 'RMSE at K = 128, polynomial and Transformer',
      [f"{Decimal(summary[128, m]['rmse_mean']):.2E}" for m in ('Polynomial', 'Transformer')], ['6.47E-17', '3.46E-8'])
at128 = [r for r in poly if r['K'] == '128']
claim('Section 4.2', 'polynomial misses in [0,1/8) and [3/8,1/2]',
      (total(at128, 'left_miss'), total(at128, 'right_miss') == total(at128, 'right_total')), (0, True))
claim('Section 4.2', 'passes on [0,1/64] at K = 2048, 4096', (sum(r['miss'] == '0' for r in small), len(small)), (0, 140))
claim('Section 4.2', 'polynomial miss rate there at K = 4096',
      f"{mean([float(r['miss_pct']) for r in small if r['K'] == '4096' and r['model'] == 'Polynomial']):.2f}", '90.54')
claim('Appendix B.5', 'labels rounded to zero, binary64', [int(r['zeros_train_fp64']) for r in constructed][-2:], [1598, 2733])
claim('Appendix B.5', 'labels rounded to zero, binary32', [int(r['zeros_xgb_train_fp32']) for r in constructed][-5:],
      [1362, 2591, 3305, 3690, 3890])
for K, expected in [(64, ['13.48', '13.18']), (128, ['50.78', '50.60'])]:
    claim('Appendix B.5', f'polynomial miss rate at K = {K}, binary64 and 256 bits',
          [f"{mean([float(r[c]) for r in poly if int(r['K']) == K]):.2f}" for c in ('miss_pct_fp64', 'miss_pct_mpfr')], expected)
table = {(int(r['K']), m): r[m+' (%)'] for r in rows('surrogates/results/table.csv')
         for m in ('ReLU', 'KAN', 'Polynomial', 'Rational', 'Spline', 'XGBoost', 'Swish')}
def cell(K, model):
    values = [Decimal(r['miss_pct']) for r in runs if int(r['K']) == K and r['model'] == model]
    m = mean(values)
    return f'{m:.2f} ± {(sum((v-m)**2 for v in values)/(len(values)-1)).sqrt():.2f}'
claim('Table 2', 'all 84 cells follow from runs.csv', sum(cell(*key) == text for key, text in table.items()), 84)

print(f'\n{sum(results)} of {len(results)} checks passed.')
raise SystemExit(0 if all(results) else 1)
