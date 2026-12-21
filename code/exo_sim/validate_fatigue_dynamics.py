"""Fatigue dynamics validation (peer assessment, output 1): F_global, F_muscle, recovery (E), subject panel, fatigue profiles.
Output: figs_validation/fig1_fatigue_over_time.png and val/fatigue_dynamics.json"""
import json, sys, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import config, fatigue_model, gait

MJB = 'val/D_high/_model/model.mjb'
OUT = '/home/sandbox/figs_validation'
os.makedirs(OUT, exist_ok=True)
scf = config.make_scenario('flat', 30); scf.incline_factor = {}
ref = config.PROFILES['ref']
T = 1800
res = {}

# (a) reference subject, muscle wise F
t, Fg, Fm = fatigue_model.compute_fatigue(MJB, scf, ref, T)
ml = fatigue_model.muscle_list()
bases = config.EMG_MUSCLES
Fb = {b: np.mean([Fm[:, i] for i, (bb, s, n) in enumerate(ml) if bb == b], 0) for b in bases}
res['ref_F_final_global'] = float(Fg[-1])
res['ref_F_final_by_muscle'] = {b: float(Fb[b][-1]) for b in bases}
res['ref_F_final_LR_maxdiff'] = float(max(abs(Fm[-1, i] - Fm[-1, i + 11]) for i in range(11)))

# (b) recovery (E): 0-15 min walking, 15-20 min rest (activation x0.02), 20-30 min walking
rest = lambda x: 1.0 if (x < 900 or x >= 1200) else 0.02
tE, FgE, FmE = fatigue_model.compute_fatigue(MJB, scf, ref, T, act_mul_fn=rest)
res['E_F_before_rest'] = float(FgE[899]); res['E_F_after_rest'] = float(FgE[1199]); res['E_F_final'] = float(FgE[-1])
# control: value of F without rest at 1200 s
res['noRest_F_at_1200'] = float(Fg[1199])

# (c) fatigue profiles B/C/D: kappa multiplier
prof = {}
for name, mult in (('B_low', 0.4), ('C_mid', 0.7), ('D_high', 1.0), ('D2_very_high', 1.5)):
    _, fg, _ = fatigue_model.compute_fatigue(MJB, scf, ref, T, kappa=config.KAPPA_DEFAULT * mult)
    prof[name] = (fg, mult); res['profile_' + name] = dict(kappa_mult=mult, F_final=float(fg[-1]))
_, f0, _ = fatigue_model.compute_fatigue(MJB, scf, ref, T, kappa=1e-4); res['profile_A_none'] = dict(F_final=float(f0[-1]))

# (d) subject panel
panel = []
import dataclasses
for sd in range(1, 9):
    s = config.random_subject(sd)
    _, fg, fm = fatigue_model.compute_fatigue(MJB, scf, s, T)
    panel.append((s, fg))
    res.setdefault('panel', []).append(dict(name=s.name, age=s.age, h=s.height, m=s.mass, fat_mul=s.fat_mul, F_final=float(fg[-1]),
                                            F_t10min=float(fg[599]), F_t20min=float(fg[1199])))
json.dump(res, open('val/fatigue_dynamics.json', 'w'), indent=1)

# ---- figure 1
fig, ax = plt.subplots(2, 2, figsize=(11, 8), dpi=130)
a = ax[0, 0]; ls = ['-', '--', ':', '-.', (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 3))]
for i, b in enumerate(bases):
    a.plot(t / 60, Fb[b], color=str(0.1 + 0.07 * i), ls=ls[i % 7], lw=1.2, label=b)
a.set_title('(a) Muscle specific fatigue F_muscle(t), reference subject (30 min flat)'); a.set_xlabel('time (min)'); a.set_ylabel('fatigue state F'); a.legend(fontsize=6, ncol=2)
a = ax[0, 1]
a.plot(t / 60, Fg, 'k-', label='no rest'); a.plot(tE / 60, FgE, 'k--', label='E: 15-20 min rest')
a.axvspan(15, 20, color='0.9'); a.set_title('(b) Fatigue and recovery (E)'); a.set_xlabel('time (min)'); a.set_ylabel('F_global'); a.legend(fontsize=8)
a = ax[1, 0]
for i, (k, (fg, m)) in enumerate(prof.items()):
    a.plot(t / 60, fg, color=str(0.1 + 0.2 * i), ls=ls[i], label=f'{k} (kappa x{m})')
a.plot(t / 60, f0, 'k:', label='A_none'); a.set_title('(c) Fatigue profiles A-D'); a.set_xlabel('time (min)'); a.set_ylabel('F_global'); a.legend(fontsize=7)
a = ax[1, 1]
for i, (s, fg) in enumerate(panel):
    a.plot(t / 60, fg, color=str(0.05 + 0.1 * i), ls=ls[i % 7], lw=1, label=f'{s.name} ({s.age} y, {s.mass:.0f} kg, rate multiplier {s.fat_mul:.2f})')
a.set_title('(d) Different virtual subjects, same protocol'); a.set_xlabel('time (min)'); a.set_ylabel('F_global'); a.legend(fontsize=6)
plt.tight_layout(); plt.savefig(f'{OUT}/fig1_fatigue_over_time.png'); print(json.dumps(res, indent=1))
