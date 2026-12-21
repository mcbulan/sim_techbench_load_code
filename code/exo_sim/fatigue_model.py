"""Generation of the fatigue state F(t): MyoSuite CumulativeFatigue (3CC-r) open loop, with nominal activations.
F does not drive the gait kinematics, it is used only as a hidden 'fatigue state' label and as a modulator of kinematics/sEMG."""
import config
import numpy as np, mujoco
from myo_sim.physics.fatigue import CumulativeFatigue
from model_builder import muscle_name

def mean_activation(base):
    a = 0.04 + sum(amp * w * np.sqrt(2 * np.pi) for (_, w, amp) in config.EMG_BURSTS[base])
    return a

def muscle_list():
    return [(b, s, muscle_name(b, s)) for s in ('r', 'l') for b in config.EMG_MUSCLES]

def compute_fatigue(mjb, scen, subj, T, act_mul_fn=None, kappa=None, seed=0, rec_mul=1.0, rest=None, full=False):
    """Returns t (1 Hz), F_global (T,), F_muscle (T, 22). kappa: time compression (dt given to CumulativeFatigue = kappa*fatigability).
        rest: (rest_at, rest_dur) rest of rest_dur (simulation s) at walking time rest_at (s). Activation is 0 during rest (3CC-r recovery).
        The returned arrays are on the walking time axis (the rest window is removed, F jumps to the post recovery values). If full=True the full timeline is also returned."""
    kappa = config.KAPPA_DEFAULT if kappa is None else kappa
    m = mujoco.MjModel.from_binary_path(mjb)
    ml = muscle_list()
    cf = CumulativeFatigue(m, frame_skip=1, sex=subj.sex, seed=seed, muscles=[x[2] for x in ml])
    cf._r = cf._r * float(rec_mul) * float(subj.rec_mul)      # recovery multiplier r (active only during rest)
    inc = np.array([scen.incline_factor.get(b, 1.0) if scen.grade > 0 else 1.0 for (b, _, _) in ml])
    base = np.array([mean_activation(b) for (b, _, _) in ml])
    massf = (subj.mass / 80.0) ** 0.5 / subj.strength_mul      # relative load: mass^0.5 / strength
    r_at, r_dur = (rest if rest else (None, 0.0))
    n = int(np.ceil(T + r_dur))
    F = np.zeros((n, len(ml))); t = np.arange(n, dtype=float)
    dt = kappa * subj.fatigability
    for i in range(n):
        if r_at is not None and r_at <= t[i] < r_at + r_dur:
            am = 0.0
        else:
            tau = t[i] if (r_at is None or t[i] < r_at) else t[i] - r_dur
            am = 1.0 if act_mul_fn is None else float(act_mul_fn(tau))
        act = np.clip(base * inc * massf * am, 0, 1)
        _, _, MF = cf.compute_act(act, dt=dt)
        F[i] = MF
    if r_at is None:
        return (t, F.mean(1), F) if not full else (t, F.mean(1), F, F.mean(1))
    nw = int(np.ceil(T)); tw = np.arange(nw, dtype=float)
    idx = np.where(tw < r_at, tw, tw + r_dur).astype(int).clip(0, n - 1)
    Fw = F[idx]
    out = (tw, Fw.mean(1), Fw)
    return out + (F.mean(1),) if full else out

if __name__ == '__main__':
    import sys, json
    from scipy.optimize import brentq
    mjb = sys.argv[1]
    scf = config.make_scenario('flat', 30); scf.incline_factor = {}
    scu = config.make_scenario('uphill', 10, 0.07); scu.incline_factor = config.INCLINE_FACTOR
    sub = config.PROFILES['ref']
    f = lambda k: compute_fatigue(mjb, scf, sub, 1800, kappa=k)[1][-1] - 0.55
    for k in (0.1, 0.3, 1, 3, 6): print('kappa', k, round(f(k) + 0.55, 3))
