"""Analysis of the pilot output: gait cycle profiles, timing agreement, and the emerging amplitude gain."""
import sys, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import config
z = np.load('results_semg_pilot/pilot_120.npz', allow_pickle=True)
names = list(z['names']); st = z['stance'][:, 0]
hs = np.nonzero(st[1:] & ~st[:-1])[0] + 1                  # right heel strike
phi = np.linspace(0, 1, 101)
def cyc(x):
    P = []
    for a, b in zip(hs[:-1], hs[1:]):
        if 80 < b - a < 160: P.append(np.interp(phi, np.linspace(0, 1, b - a), x[a:b]))
    return np.array(P)
def template(base):
    t = np.full_like(phi, 0.04)
    for c, w, amp in config.EMG_BURSTS[base]:
        for sh in (-1, 0, 1): t += amp * np.exp(-0.5 * ((phi - c - sh) / w) ** 2)
    return t
EM = ['glmax1', 'vaslat', 'recfem', 'bflh', 'gaslat', 'soleus', 'tibant']
out = {'n_cycles': int(len(hs) - 1), 'muscles': {}}
fig, ax = plt.subplots(2, 4, figsize=(9, 4.2)); ax = ax.ravel()
for i, b in enumerate(EM):
    k = names.index(b + '_r'); P = cyc(z['U0.0'][:, k]); mu = P.mean(0); T = template(b)
    r = float(np.corrcoef(mu, T)[0, 1])
    pk = float(phi[mu.argmax()]); pkT = float(phi[T.argmax()])
    d = abs(pk - pkT); d = min(d, 1 - d)
    out['muscles'][b] = dict(corr_template=round(r, 2), peak_phase=round(pk, 2), template_peak=round(pkT, 2), peak_diff=round(d, 2))
    ax[i].plot(phi * 100, mu / mu.max(), 'k-', label='physics'); ax[i].plot(phi * 100, T / T.max(), 'k--', label='template')
    ax[i].set_title(b, fontsize=8); ax[i].tick_params(labelsize=7)
ax[0].legend(fontsize=6); ax[7].axis('off')
fig.supxlabel('gait cycle (%)', fontsize=8); fig.supylabel('normalised activation', fontsize=8)
fig.tight_layout(); fig.savefig('results_semg_pilot/fig_profiles_bw.png', dpi=200)
# amplitude gain: mean activation ratio (fatigued / fresh), per muscle and per level
rows = []
tags = ['U0.2', 'U0.4', 'U0.6', 'M900', 'M1799']
fig2, ax2 = plt.subplots(figsize=(4.2, 3))
for b in EM:
    k = names.index(b + '_r'); base = z['U0.0'][:, k].mean()
    out['muscles'][b]['gain'] = {t: round(float(z[t][:, k].mean() / base), 2) for t in tags}
    ax2.plot([0, .2, .4, .6], [1] + [z[t][:, k].mean() / base for t in tags[:3]], marker='o', ms=3, lw=1, label=b)
fv = np.array([0, .2, .4, .6]); ax2.plot(fv, 1 + 0.8 * fv, 'k:', lw=2, label='hand-coded 1+0.8F')
ax2.plot(fv, 1 / (1 - fv), 'k-.', lw=1, label='single muscle 1/(1-F)')
ax2.set_xlabel('uniform fatigue level F'); ax2.set_ylabel('mean activation ratio'); ax2.legend(fontsize=5); ax2.tick_params(labelsize=7)
fig2.tight_layout(); fig2.savefig('results_semg_pilot/fig_gain_bw.png', dpi=200)
out['quality'] = dict(root_moment_rms_Nm=np.sqrt((z['res_root'][:, 3:] ** 2).mean(0)).round(0).tolist(),
                      bw_N=float(z['mass'] * 9.81), saturation_frac_U0=float((z['U0.0'] > 0.99).mean()),
                      mean_act_by_level={t: round(float(z[t].mean()), 3) for t in ['U0.0'] + tags})
json.dump(out, open('results_semg_pilot/summary.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
