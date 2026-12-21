"""Gate 2 report: map.json -> map.md and a black and white figure. Usage: python gate2_report.py --dir results_gate2"""
import argparse, json, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

MET = [('detect', 'Detection rate'), ('lat_med', 'Median latency (s)'), ('unnec_frac', 'Unnecessary assist fraction'),
       ('miss_frac', 'Missed assist fraction'), ('fa_ctrl', 'Control false alarm rate'), ('F_mae', 'Index MAE')]
STY = {'clock': ('k', ':', 's'), 'clock_or': ('0.5', '-.', 'x'), 'gbm': ('k', '--', '^'), 'mamba': ('k', '-', 'o')}
NAME = {'clock': 'Clock', 'clock_or': 'Clock (fatigue-only curve)', 'gbm': 'GBM', 'mamba': 'Mamba'}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dir', default='results_gate2'); a = ap.parse_args()
    R = json.load(open(os.path.join(a.dir, 'map.json')))
    rows = {}
    for k, v in R.items():
        ax, lev, sg, m = k.split('|'); rows.setdefault((ax, float(sg)), {}).setdefault(lev, {})[m] = v
    L = ['# Gate 2 map (sim_data bench)\n', 'Each cell: detection rate / median latency (s) / unnecessary assist rate / missed assist rate / control false alarm rate. n_fat and n_ctrl are in the last row.\n']
    for (ax, sg), levs in rows.items():
        L.append(f'\n## Axis: {ax}, noise sigma = {sg}\n')
        L.append('| Level | Model | Detect | Latency | Unnec | Miss | FA ctrl | F MAE | n_fat/n_ctrl |\n|---|---|---|---|---|---|---|---|---|')
        for lev, ms in levs.items():
            for m in ('clock', 'clock_or', 'gbm', 'mamba'):
                if m not in ms: continue
                r = ms[m]
                L.append(f"| {lev} | {NAME[m]} | {r['detect']:.2f} | {r['lat_med']:.0f} | {r['unnec_frac']:.2f} | {r['miss_frac']:.2f} | {r['fa_ctrl']:.2f} | {r['F_mae']:.3f} | {r['n_fat']}/{r['n_ctrl']} |")
    open(os.path.join(a.dir, 'map.md'), 'w').write('\n'.join(L) + '\n')
    # figure: column = axis, row = metric (noise 0)
    axes = ['scale', 'kmul', 'confounder']; mets = [m for m in MET if m[0] in ('detect', 'lat_med', 'unnec_frac', 'fa_ctrl')]
    fig, A = plt.subplots(len(mets), len(axes), figsize=(9, 8), squeeze=False)
    for j, ax in enumerate(axes):
        levs = rows.get((ax, 0.0), {})
        for i, (mk, ml) in enumerate(mets):
            for m in ('clock', 'clock_or', 'gbm', 'mamba'):
                xs = [l for l in levs if m in levs[l]]; ys = [levs[l][m][mk] for l in xs]
                c, ls, mr = STY[m]; A[i][j].plot(range(len(xs)), ys, color=c, ls=ls, marker=mr, mfc='w', label=NAME[m])
            A[i][j].set_xticks(range(len(levs))); A[i][j].set_xticklabels(list(levs), fontsize=8)
            if j == 0: A[i][j].set_ylabel(ml, fontsize=8)
            if i == 0: A[i][j].set_title({'scale': 'Effect scale', 'kmul': 'Fatigue rate multiplier', 'confounder': 'Confounding events'}[ax], fontsize=9)
            A[i][j].grid(alpha=.3)
    A[0][0].legend(fontsize=7); plt.tight_layout(); plt.savefig(os.path.join(a.dir, 'fig_gate2_bw.png'), dpi=200)
    # noise x scale
    fig, A = plt.subplots(1, 2, figsize=(8, 3.2))
    sig = sorted({s for (ax, s) in rows if ax == 'scale'})
    for k, (mk, ml) in enumerate([('detect', 'Detection rate'), ('lat_med', 'Median latency (s)')]):
        for m, ls in (('gbm', '--'), ('mamba', '-')):
            for s, mk2 in zip(sig, ['o', 's', '^', 'v']):
                levs = rows[('scale', s)]; xs = list(levs); A[k].plot(range(len(xs)), [levs[l][m][mk] for l in xs], color='k', ls=ls, marker=mk2, mfc='w', label=f'{NAME[m]} sigma {s}')
        A[k].set_xticks(range(len(xs))); A[k].set_xticklabels(xs); A[k].set_xlabel('Effect scale'); A[k].set_ylabel(ml); A[k].grid(alpha=.3)
    A[0].legend(fontsize=6); plt.tight_layout(); plt.savefig(os.path.join(a.dir, 'fig_gate2_noise_bw.png'), dpi=200)


if __name__ == '__main__':
    main()
