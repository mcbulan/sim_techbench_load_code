"""Sourced range table for the fatigue effect coefficients, and sampling (v5).
For each effect: family, magnitude range [lo, hi] at F=1, sign probability if the sign is uncertain,
nominal value (single subject mode), source, and evidence level. The values are
'assumption ranges derived from the direction of the literature and from magnitude bounds', they are not exact measurements (see evidence level).
Evidence level: Q = direct quantitative report, Y = direction report (magnitude assumed), V = physical assumption only.
"""
import numpy as np
import config

# name: (config dict, key, family, lo, hi, p_positive, nominal, evidence, source)
# p_positive: if None the sign is fixed positive. Otherwise the probability that the sign is + (0.5 for uncertain sign).
# '+' direction: step_loss>0 shortens the step, cad_gain>0 raises cadence, clear_loss>0 lowers foot clearance,
#           width_gain>0 widens the step, rms_gain>0 raises the sEMG amplitude.
EFFECTS = {
    'step_loss':     ('FATIGUE', 'spatiotemporal', 0.01, 0.10, 0.5, 0.05, 'Y', 'Lu 2012 (running, -1.8 percent), Pereira 2011 and Hanley 2015 (small increase): mixed sign'),
    'cad_gain':      ('FATIGUE', 'spatiotemporal', 0.01, 0.06, 0.5, 0.04, 'Y', 'Lu 2012 (+0.1 1/s), Pereira 2011 and Hanley 2015 (decrease): mixed sign'),
    'cv_end':        ('FATIGUE', 'variability',    0.03, 0.06, None, 0.04, 'Y', 'Nagano 2014, Lehnen 2020: variability increases (magnitude is an assumption)'),
    'width_gain':    ('FATIGUE', 'variability',    0.00, 0.12, 0.5, 0.05, 'Y', 'Nagano 2014, Lehnen 2020: width variability increases, mean is uncertain'),
    'lean_add_deg':  ('FATIGUE', 'trunk',          1.1, 6.0, None, 3.0, 'Q', 'Sackey 2019 (+1.14 degrees), Yazdani 2026 (spine angle +52 percent): lower bound measured, upper bound assumed'),
    'arm_loss':      ('FATIGUE', 'arm',            0.15, 0.50, None, 0.30, 'V', 'Direction: physical assumption (Drebinger 2020 smaller arm swing increase under fatigue, Pontzer 2009 and MacLellan 2019 mechanism). Magnitude: no direct quantitative source, assumption'),
    'drop_m':        ('FATIGUE', 'lower_limb',     0.01, 0.04, None, 0.025, 'Y', 'Yazdani 2026 (knee angle +11 percent, thigh collapse +8 percent): magnitude is an assumption'),
    'clear_loss':    ('FATIGUE', 'lower_limb',     0.02, 0.20, 0.5, 0.10, 'Y', 'Nagano 2014, Zhang 2026 (decrease), Jin 2022 (increase): mixed sign'),
    'toe_loss':      ('FATIGUE', 'lower_limb',     0.05, 0.30, None, 0.15, 'V', 'Push off decreases under plantar flexor fatigue: physical assumption'),
    'mdf_shift':     ('EMG_FATIGUE', 'emg_spectral', 0.10, 0.40, None, 0.25, 'Q', 'Krogh-Lund 1991-1993, Kilby and Prasad 2013: MDF drop 15-60 percent (isometric), lower to middle part of the range for dynamic low load'),
    'rms_gain':      ('EMG_FATIGUE', 'emg_amplitude', 0.20, 1.20, None, 0.60, 'Y', 'Isometric RMS rise 120-400 percent, lower part of the range assumed for the low load of walking'),
}
FAMILIES = sorted({v[1] for v in EFFECTS.values()})
NEUTRAL = dict(step_loss=0.0, cad_gain=0.0, cv_end=0.02, width_gain=0.0, lean_add_deg=0.0, arm_loss=0.0,
               drop_m=0.0, clear_loss=0.0, toe_loss=0.0, mdf_shift=0.0, rms_gain=0.0)
GROUPS = {'all_emg': ('emg_spectral', 'emg_amplitude'),
          'all_kin': ('spatiotemporal', 'variability', 'trunk', 'arm', 'lower_limb')}

def nominal():
    return {k: v[5] for k, v in EFFECTS.items()}

def expand(exclude):
    out = set()
    for e in exclude or ():
        out.update(GROUPS.get(e, (e,)))
    bad = out - set(FAMILIES)
    if bad: raise ValueError(f'unknown family: {bad}')
    return out

def sample_effects(seed, exclude=(), scale=1.0):
    """Samples effect magnitudes uniformly within the range, and the sign with a probability if the sign is uncertain. Updates the config dicts.
        exclude: family names to exclude (a neutral value is assigned). scale: magnitude multiplier (stress test)."""
    r = np.random.default_rng(20_000 + seed)
    ex = expand(exclude)
    vals = {}
    for k, (d, fam, lo, hi, pp, nom, ev, src) in EFFECTS.items():
        mag = r.uniform(lo, hi)
        sg = 1.0 if pp is None else (1.0 if r.uniform() < pp else -1.0)
        v = 0.02 + (mag - 0.02) * scale if k == 'cv_end' else sg * mag * scale   # cv_end: the increase above the 0.02 floor is scaled
        vals[k] = NEUTRAL[k] if fam in ex else float(v)
    for k, v in vals.items():
        (config.FATIGUE if EFFECTS[k][0] == 'FATIGUE' else config.EMG_FATIGUE)[k] = v
    noise = float(r.uniform(0.8, 2.0))
    return dict(vals, imu_noise_scale=noise, excluded=sorted(ex), scale=scale)

def set_nominal(exclude=(), scale=1.0):
    ex = expand(exclude)
    for k, (d, fam, lo, hi, pp, nom, ev, src) in EFFECTS.items():
        v = NEUTRAL[k] if fam in ex else (0.02 + (nom - 0.02) * scale if k == 'cv_end' else nom * scale)
        (config.FATIGUE if d == 'FATIGUE' else config.EMG_FATIGUE)[k] = v
