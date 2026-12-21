"""English summary: aggregation of seed repeats. Seed 0 (results_v5) + 101, 202, 303 (results_v5_seeds).
Output: results_v5_seeds/seed_summary.json and seed_summary.md"""
import json, os, numpy as np
R0 = 'results_v5'; RS = 'results_v5_seeds'
summ = json.load(open(f'{R0}/summary/summary.json')) if os.path.exists(f'{R0}/summary/summary.json') else json.load(open(f'{R0}/summary.json'))
sm = json.load(open(f'{RS}/summary.json'))
la0 = json.load(open(f'{R0}/level_alarm/level_alarm.json'))
las = json.load(open(f'{RS}/level_alarm/level_alarm.json'))
sel = json.load(open(f'{RS}/selection.json'))
SEEDS = [0, 101, 202, 303]
KEYS = [('auroc', 'AUROC'), ('detect_rate', 'Detection rate'), ('latency_median_s', 'Median latency (s)'),
        ('false_alarm_ctrl_session_rate', 'Control false alarm (sessions)'), ('F_mae', 'F MAE'),
        ('cause_macro_f1', 'Cause macro F1'), ('pose_r2_mean', 'Pose R2')]
LK = [('acc_exact', 'Level accuracy'), ('acc_within1', '+-1 level'), ('mae_level', 'Level MAE'), ('qw_kappa', 'QW kappa')]
out = {}
for M in ['GraphMamba', 'MambaOnly']:
    rows = {}
    for s in SEEDS:
        if s == 0: d = summ[f'{M}_calib']; l = la0[f'{M}_calib']
        else: d = sm[f'{M}_calib_s{s}']; l = las[f'{M}_calib_s{s}']
        rows[s] = {k: d[k] for k, _ in KEYS}
        rows[s].update({k: l[k] for k, _ in LK})
    out[M] = rows
json.dump(dict(per_seed=out, selection=sel), open(f'{RS}/seed_summary.json', 'w'), indent=1)
L = []
def stat(v): v = np.array(v, float); return v.mean(), v.std(ddof=1), v.min(), v.max()
for M in out:
    L += [f'### {M}', '', '| Measure | ' + ' | '.join(f's{s}' for s in SEEDS) + ' | Mean | SD | Min | Max |', '|---|' + '---|' * (len(SEEDS) + 4)]
    for k, n in KEYS + LK:
        v = [out[M][s][k] for s in SEEDS]; m, sd, lo, hi = stat(v)
        L.append(f'| {n} | ' + ' | '.join(f'{x:.3f}' for x in v) + f' | {m:.3f} | {sd:.3f} | {lo:.3f} | {hi:.3f} |')
    L.append('')
L += ['### Difference between models (same seed pair, GraphMamba - MambaOnly)', '', '| Measure | ' + ' | '.join(f's{s}' for s in SEEDS) + ' | Mean diff | Seed SD (GM) | Seed SD (MO) |', '|---|' + '---|' * (len(SEEDS) + 3)]
for k, n in KEYS + LK:
    d = [out['GraphMamba'][s][k] - out['MambaOnly'][s][k] for s in SEEDS]
    sg = stat([out['GraphMamba'][s][k] for s in SEEDS])[1]; sq = stat([out['MambaOnly'][s][k] for s in SEEDS])[1]
    L.append(f'| {n} | ' + ' | '.join(f'{x:+.3f}' for x in d) + f' | {np.mean(d):+.3f} | {sg:.3f} | {sq:.3f} |')
open(f'{RS}/seed_summary.md', 'w').write('\n'.join(L))
print('\n'.join(L))
