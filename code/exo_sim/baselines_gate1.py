"""Gate 1: clock, scenario aware clock, labelled (oracle) clock, constant predictor, and feature based (GBM) baselines.
Same sessions, same subject wise 5 fold cross validation (train.make_folds), same alarm logic (evaluate.py).
Usage:
  python baselines_gate1.py --data data/v5_train/npz --out results_v5_baselines
Then:
  python evaluate.py --results results_v5_baselines/* --out results_v5_baselines/summary
OS independent, does not require torch.
"""
import argparse, os, json
import numpy as np
from data import load_sessions, Normalizer
from train import make_folds


def kind_of(s):
    # flat or uphill (from the session name)
    return s.scenario.split('_')[0]


class ClockCurve:
    """Time dependent mean curve. Uses only t_end, binning plus linear interpolation."""
    def __init__(self, sessions, width=10.0):
        t = np.concatenate([s.t_end for s in sessions]); self.edges = np.arange(0, t.max() + width, width)
        self.c = 0.5 * (self.edges[:-1] + self.edges[1:])
        self.fat = self._mean(sessions, t, 'fat_state'); self.F = self._mean(sessions, t, 'F')

    def _mean(self, sessions, t, key):
        v = np.concatenate([getattr(s, key) for s in sessions]); idx = np.clip(np.digitize(t, self.edges) - 1, 0, len(self.c) - 1)
        out = np.full(len(self.c), np.nan)
        for i in range(len(self.c)):
            m = idx == i
            if m.any(): out[i] = v[m].mean()
        ok = ~np.isnan(out)
        return np.interp(self.c, self.c[ok], out[ok])

    def predict(self, t):
        return np.interp(t, self.c, self.fat), np.interp(t, self.c, self.F)


def save(out_dir, s, p, F_hat):
    os.makedirs(os.path.join(out_dir, 'preds'), exist_ok=True)
    T = s.nw
    np.savez_compressed(os.path.join(out_dir, 'preds', s.name + '.npz'),
        p_fat=p.astype(np.float32), F_hat=F_hat.astype(np.float32), Ff_hat=F_hat.astype(np.float32),
        cause_prob=np.full((T, 3), 1 / 3, np.float32), pose_hat=np.zeros_like(s.pose), pose_true=s.pose, pmask=s.pmask,
        F=s.F, F_fore=s.F_fore, fore_mask=s.fore_mask, fat_state=s.fat_state, cause=s.cause, evtype=s.evtype,
        t_end=s.t_end, onset_t=np.float64(s.onset_t), fatigue_off=np.int64(int(s.fatigue_off)), scenario=np.str_(s.scenario),
        subject=np.int64(s.subject))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/v5_train/npz'); ap.add_argument('--out', default='results_v5_baselines')
    ap.add_argument('--folds', type=int, default=5); ap.add_argument('--no_gbm', action='store_true')
    a = ap.parse_args()
    S = load_sessions(a.data); folds = make_folds([s.subject for s in S], a.folds)
    names = ['B0_constant', 'B1_clock', 'B2_clock_scenario', 'B3_clock_oracle_label']
    if not a.no_gbm: names.append('B4_gbm_features')
    for k, ts in enumerate(folds):
        tr = [s for s in S if s.subject not in ts]; te = [s for s in S if s.subject in ts]
        const_p = float(np.concatenate([s.fat_state for s in tr]).mean()); const_F = float(np.concatenate([s.F for s in tr]).mean())
        clock = ClockCurve(tr)
        sc = {kd: ClockCurve([s for s in tr if kind_of(s) == kd]) for kd in ('flat', 'uphill')}
        orc = {(kd, off): ClockCurve([s for s in tr if kind_of(s) == kd and s.fatigue_off == off]) for kd in ('flat', 'uphill') for off in (False, True)}
        if not a.no_gbm:
            from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
            nm = Normalizer('calib').fit(tr)
            Xtr = np.concatenate([nm.transform(s) for s in tr]); ytr = np.concatenate([s.fat_state for s in tr]); Ftr = np.concatenate([s.F for s in tr])
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0).fit(Xtr, ytr > 0.5)
            reg = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, random_state=0).fit(Xtr, Ftr)
        for s in te:
            T = s.nw
            save(os.path.join(a.out, names[0]), s, np.full(T, const_p), np.full(T, const_F))
            p, f = clock.predict(s.t_end); save(os.path.join(a.out, names[1]), s, p, f)
            p, f = sc[kind_of(s)].predict(s.t_end); save(os.path.join(a.out, names[2]), s, p, f)
            p, f = orc[(kind_of(s), s.fatigue_off)].predict(s.t_end); save(os.path.join(a.out, names[3]), s, p, f)
            if not a.no_gbm:
                X = nm.transform(s); save(os.path.join(a.out, names[4]), s, clf.predict_proba(X)[:, 1], np.clip(reg.predict(X), 0, 1))
        print('fold', k, 'done', flush=True)


if __name__ == '__main__':
    main()
