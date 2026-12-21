"""3CC-r recovery parameter r sweep (v5). Reference subject, 30 min walking (F_final about 0.55), then 15 min rest.
For each rec_mul, the exponential decay time constant of F during rest and the half recovery time are computed. Target: circulation / MFCV recovery
time constant of 2-4 min (as in reports like Satheesh Kumar 1995), agreement with the sourced range. Result: val/recovery_sweep.json."""
import json, sys, numpy as np, config, fatigue_model
MJB = 'val/A_none/_model/model.mjb'
sc = config.make_scenario('flat', 30); sc.incline_factor = {}
ref = config.PROFILES['ref']
kap = config.KAPPA_DEFAULT
phys_walk = 1800.0; phys_rest = 900.0
res = {}
for rm in (0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5):
    # for real time kappa (physiological s = simulation s / depends on fatigability): rest window is returned with kappa
    dt = kap * ref.fatigability
    sim_rest = phys_rest        # real time mode (kappa=KAPPA_DEFAULT): 1 simulation s = 1 real s
    # in this file 1 simulation second = dt physiological seconds; walking 1800 s simulation = kappa*1800*fat physiological
    T = 1800.0
    t, Fg, Fm, Ffull = fatigue_model.compute_fatigue(MJB, sc, ref, T, None, kap, 0, rec_mul=rm, rest=(T, sim_rest), full=True)
    F0 = Ffull[int(T) - 1]
    rest_curve = Ffull[int(T):]
    tmin = np.arange(len(rest_curve)) / 60.0           # real minutes
    x = (rest_curve - rest_curve[-1]) / max(F0 - rest_curve[-1], 1e-9)
    def tfrac(fr):
        i = np.argmax(x <= fr); return float(tmin[i]) if (x <= fr).any() else None
    res[str(rm)] = dict(F_walk_end=float(F0), F_after_rest=float(rest_curve[-1]), t_half_min=tfrac(0.5), t_1_over_e_min=tfrac(np.exp(-1)),
                        recovered_at_1min=float(1 - np.interp(1.0, tmin, rest_curve) / F0), recovered_at_4min=float(1 - np.interp(4.0, tmin, rest_curve) / F0))
    print(rm, res[str(rm)], flush=True)
json.dump(res, open('val/recovery_sweep.json', 'w'), indent=1)
