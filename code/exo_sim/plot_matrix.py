"""Figure 3: A-E matrix and effect family exclusion summary (black and white, English labels)."""
import json, pickle, sys, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'font.family': 'serif'})
tag = sys.argv[1]  # example: val/v5_eval_GraphMamba_calib
R = json.load(open(tag + '.json')); T = pickle.load(open(tag + '_traces.pkl', 'rb'))
os.makedirs('val/figs_v5', exist_ok=True)
H = ['', '//', '\\\\', 'xx', '..', '++']
# (a) by condition
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
cs = [c for c in ['B_low', 'C_mid', 'D_high', 'D2_veryhigh'] if c in R['cond']]
lab = {'B_low': 'B', 'C_mid': 'C', 'D_high': 'D', 'D2_veryhigh': 'D2'}
for a, (k, t) in zip(ax[:2], [('auroc', 'AUROC'), ('level_exact', 'Level accuracy')]):
    v = [R['cond'][c][k] for c in cs]
    a.bar(range(len(cs)), v, color='0.75', edgecolor='k', hatch='//'); a.set_xticks(range(len(cs))); a.set_xticklabels([lab[c] for c in cs])
    a.set_title(t); a.set_ylim(0, 1.02); a.set_xlabel('fatigue profile')
v = [R['cond'][c]['F_mae'] for c in cs]
ax[2].bar(range(len(cs)), v, color='0.75', edgecolor='k', hatch='..'); ax[2].set_xticks(range(len(cs))); ax[2].set_xticklabels([lab[c] for c in cs])
ax[2].set_title('F MAE'); ax[2].set_xlabel('fatigue profile')
plt.tight_layout(); plt.savefig('val/figs_v5/fig3a_matrix.png', dpi=300); plt.close()
# (b) exclusion
if 'excl' in R:
    ex = R['excl']; ks = list(ex)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax[0].barh(range(len(ks)), [ex[k]['dF_hat_final_vs_D'] for k in ks], color='0.75', edgecolor='k', hatch='//')
    ax[0].set_yticks(range(len(ks))); ax[0].set_yticklabels([k[2:] for k in ks]); ax[0].axvline(0, color='k', lw=0.6)
    ax[0].set_xlabel('change in final estimated F vs full effects')
    ax[1].barh(range(len(ks)), [ex[k]['auroc'] if ex[k]['auroc'] else 0 for k in ks], color='0.75', edgecolor='k', hatch='..')
    ax[1].set_yticks(range(len(ks))); ax[1].set_yticklabels([]); ax[1].set_xlim(0, 1.02); ax[1].set_xlabel('AUROC')
    plt.tight_layout(); plt.savefig('val/figs_v5/fig3b_exclusion.png', dpi=300); plt.close()
# (c) rest trace
if 'E_rest' in T:
    n = min(4, len(T['E_rest']))
    fig, ax = plt.subplots(1, n, figsize=(7.2, 2.2), sharey=True)
    ax = np.atleast_1d(ax)
    for a, x in zip(ax, T['E_rest'][:n]):
        t = np.asarray(x['t_end']) / 60
        a.plot(t, x['F'], 'k-', label='true F'); a.plot(t, x['Fc'], 'k--', label='estimated F')
        a.set_xlabel('time (min)'); a.set_title(x['name'].split('_')[0], fontsize=7)
    ax[0].set_ylabel('fatigue index'); ax[0].legend(fontsize=6, frameon=False)
    plt.tight_layout(); plt.savefig('val/figs_v5/fig3c_rest_tracking.png', dpi=300); plt.close()
print('ok')
