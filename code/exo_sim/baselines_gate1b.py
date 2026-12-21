"""Gate 1 extra baselines (reviewer request): sEMG median frequency threshold and CUSUM change point.
Same sessions, same subject wise 5 fold cross validation, same alarm logic.
Input is only the existing features: sEMG MDF and log RMS (calibrated on the first 60 s, then frozen).
Thresholds are chosen only from the window F1 in the training fold. OS independent, does not require torch.
"""
import argparse, os
import numpy as np
from data import load_sessions
from train import make_folds
from baselines_gate1 import save

K = 24
CH = np.arange(22)
I_RMS, I_MDF = 78 + 3 * CH, 78 + 3 * CH + 1


def scores(s):
    """Relative MDF drop and log RMS rise with respect to calibration, averaged over channels."""
    x = s.x
    ref = x[:K].mean(0)
    mdf = ((ref[I_MDF] - x[:, I_MDF]) / (np.abs(ref[I_MDF]) + 1e-6)).mean(1)
    rms = (x[:, I_RMS] - ref[I_RMS]).mean(1)
    return mdf, rms


def cusum(z, k, h):
    S, out = 0.0, np.zeros(len(z))
    for i, v in enumerate(z):
        S = max(0.0, S + v - k)
        out[i] = 1.0 if S > h else 0.0
    return out


def f1(y, p):
    tp = (y * p).sum(); fp = ((1 - y) * p).sum(); fn = (y * (1 - p)).sum()
    return 2 * tp / (2 * tp + fp + fn + 1e-9)


def fit_thr(tr, f):
    z = np.concatenate([f(s) for s in tr]); y = np.concatenate([s.fat_state for s in tr])
    grid = np.quantile(z, np.linspace(0.05, 0.95, 37))
    best = max(grid, key=lambda t: f1(y, (z > t).astype(float)))
    return float(best)


def fit_cusum(tr, f):
    zs = [f(s) for s in tr]; sd = np.concatenate(zs).std() + 1e-9
    y = np.concatenate([s.fat_state for s in tr]); best, bp = -1, None
    for k in (0.0, 0.25, 0.5, 1.0):
        for h in (0.5, 1, 2, 4, 8, 16):
            p = np.concatenate([cusum(z / sd, k, h) for z in zs]); sc = f1(y, p)
            if sc > best: best, bp = sc, (k, h)
    return bp[0], bp[1], float(sd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/v5_train/npz'); ap.add_argument('--out', default='results_v5_baselines')
    a = ap.parse_args()
    S = load_sessions(a.data); folds = make_folds([s.subject for s in S], 5)
    # sign check: under fatigue the MDF drop and the RMS rise must be positive
    fz = [s for s in S if s.fat_state.max() > 0]
    print('MDF drop mean (fatigued window)', np.mean(np.concatenate([scores(s)[0][s.fat_state > 0] for s in fz])),
          'RMS rise', np.mean(np.concatenate([scores(s)[1][s.fat_state > 0] for s in fz])), flush=True)
    fm = lambda s: scores(s)[0]
    fc = lambda s: (lambda m, r: m / (m.std() + 1e-9) + r / (r.std() + 1e-9))(*scores(s))
    for k, ts in enumerate(folds):
        tr = [s for s in S if s.subject not in ts]; te = [s for s in S if s.subject in ts]
        t5 = fit_thr(tr, fm); k6, h6, sd6 = fit_cusum(tr, fm); k7, h7, sd7 = fit_cusum(tr, fc)
        Fm = float(np.concatenate([s.F[s.fat_state > 0] for s in tr]).mean())
        print('fold', k, 'thr', round(t5, 4), 'cusum mdf', k6, h6, 'cusum comb', k7, h7, flush=True)
        for s in te:
            p5 = (fm(s) > t5).astype(float); p6 = cusum(fm(s) / sd6, k6, h6); p7 = cusum(fc(s) / sd7, k7, h7)
            for nm, p in (('B5_mdf_threshold', p5), ('B6_cusum_mdf', p6), ('B7_cusum_emg', p7)):
                save(os.path.join(a.out, nm), s, p, p * Fm)


if __name__ == '__main__':
    main()
