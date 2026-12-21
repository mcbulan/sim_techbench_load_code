"""Threshold independent re-evaluation of the clock baselines (reviewer request and consistency fix).
The old B1/B2 clock curve saturated above 0.5 in p_fat, and with an alarm threshold of 0.5 the result depended on floating point rounding at equality.
Here the threshold is chosen in the training fold from the window F1 (same rule as B5), and the alarm comes from the binary stream."""
import argparse, os
import numpy as np
from data import load_sessions
from train import make_folds
from baselines_gate1 import save, ClockCurve, kind_of
from baselines_gate1b import f1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', default='data/v5_train/npz'); ap.add_argument('--out', default='results_v5_baselines')
    a = ap.parse_args(); S = load_sessions(a.data); folds = make_folds([s.subject for s in S], 5)
    grid = np.linspace(0.05, 0.95, 91)
    for k, ts in enumerate(folds):
        tr = [s for s in S if s.subject not in ts]; te = [s for s in S if s.subject in ts]
        clock = ClockCurve(tr); sc = {kd: ClockCurve([s for s in tr if kind_of(s) == kd]) for kd in ('flat', 'uphill')}
        y = np.concatenate([s.fat_state for s in tr])
        pg = np.concatenate([clock.predict(s.t_end)[0] for s in tr])
        th = max(grid, key=lambda t: f1(y, (pg >= t).astype(float)))
        ps = np.concatenate([sc[kind_of(s)].predict(s.t_end)[0] for s in tr])
        th2 = max(grid, key=lambda t: f1(y, (ps >= t).astype(float)))
        Fm = float(np.concatenate([s.F[s.fat_state > 0] for s in tr]).mean())
        print('fold', k, 'thr clock', round(float(th), 3), 'scenario', round(float(th2), 3), flush=True)
        for s in te:
            p = (clock.predict(s.t_end)[0] >= th).astype(float); save(os.path.join(a.out, 'B1c_clock_cal'), s, p, p * Fm)
            p = (sc[kind_of(s)].predict(s.t_end)[0] >= th2).astype(float); save(os.path.join(a.out, 'B2c_scenario_clock_cal'), s, p, p * Fm)

if __name__ == '__main__': main()
