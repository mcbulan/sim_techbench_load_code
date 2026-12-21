"""Pilot robustness comparison: different windows (120 s, 600 s) and activation penalties (LAMF 0.1, 1, 10)."""
import json, numpy as np, config
D = 'results_semg_pilot/'
files = {'t120_lam1': 'pilot_120.npz', 't600_lam1': 'pilot_600.npz', 't120_lam10': 'pilot_120_lam10.npz', 't120_lam0.1': 'pilot_120_lam0.1.npz'}
EM = ['glmax1', 'vaslat', 'recfem', 'bflh', 'gaslat', 'soleus', 'tibant']
phi = np.linspace(0, 1, 101)
def template(base):
    t = np.full_like(phi, 0.04)
    for c, w, amp in config.EMG_BURSTS[base]:
        for sh in (-1, 0, 1): t += amp * np.exp(-0.5 * ((phi - c - sh) / w) ** 2)
    return t
res = {}; prof = {}
for tag, f in files.items():
    z = np.load(D + f, allow_pickle=True); names = list(z['names']); st = z['stance'][:, 0]
    hs = np.nonzero(st[1:] & ~st[:-1])[0] + 1
    def cyc(x):
        P = [np.interp(phi, np.linspace(0, 1, b - a), x[a:b]) for a, b in zip(hs[:-1], hs[1:]) if 80 < b - a < 160]
        return np.array(P).mean(0)
    r = {'quality_root_rms': np.sqrt((z['res_root'][:, 3:] ** 2).mean(0)).round(0).tolist(), 'sat': round(float((z['U0.0'] > .99).mean()), 3), 'm': {}}
    for b in EM:
        k = names.index(b + '_r'); mu = cyc(z['U0.0'][:, k]); prof[(tag, b)] = mu; T = template(b)
        base = z['U0.0'][:, k].mean()
        r['m'][b] = dict(corr=round(float(np.corrcoef(mu, T)[0, 1]), 2), peak=round(float(phi[mu.argmax()]), 2),
                         g04=round(float(z['U0.4'][:, k].mean() / base), 2), gM=round(float(z['M1799'][:, k].mean() / base), 2))
    res[tag] = r
# agreement between profiles (reference t120_lam1)
cons = {}
for tag in files:
    if tag == 't120_lam1': continue
    cons[tag] = {b: round(float(np.corrcoef(prof[(tag, b)], prof[('t120_lam1', b)])[0, 1]), 2) for b in EM}
out = dict(runs=res, profile_consistency_vs_t120_lam1=cons)
json.dump(out, open(D + 'robust_summary.json', 'w'), indent=1)
print('muscle  ' + '  '.join(f'{t:>26}' for t in files))
for b in EM:
    print(f'{b:7s}', '  '.join(f"r={res[t]['m'][b]['corr']:5.2f} pk={res[t]['m'][b]['peak']:4.2f} g.4={res[t]['m'][b]['g04']:4.2f} gM={res[t]['m'][b]['gM']:4.2f}" for t in files))
print(cons); print({t: (res[t]['quality_root_rms'], res[t]['sat']) for t in files})
