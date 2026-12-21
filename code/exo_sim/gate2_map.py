"""Gate 2: map of effect size x confounding event level x sensor noise x fatigue rate.
Training: data/v5_train (only). Evaluation: data/v5_matrix/<condition> (subjects 100+ not seen in training).
Models: clock (B1), GBM (146 features), Mamba (5 fold ensemble mean, ep60).
Usage: python gate2_map.py --out results_gate2 [--noise 0 0.25 0.5 1.0]
"""
import argparse, json, os, glob
import numpy as np, torch
from data import load_sessions, Normalizer, Item, collate, node_index, modality_mask
from train import make_folds, forward
from models import build
from baselines_gate1 import ClockCurve
from bench_metrics import cell_metrics
torch.set_num_threads(1)

AXES = {
    'scale': [('0.25', 'X_scale025', 'A_none'), ('0.5', 'X_scale05', 'A_none'), ('1.0', 'D_high', 'A_none'), ('1.5', 'X_scale15', 'A_none')],
    'kmul': [('0.4', 'B_low', 'A_none'), ('0.7', 'C_mid', 'A_none'), ('1.0', 'D_high', 'A_none'), ('1.4', 'D2_veryhigh', 'A_none')],
    'confounder': [('none', 'G_ev_none', 'C_ev_none'), ('default', 'D_high', 'A_none'), ('voluntary', 'G_ev_voluntary', 'C_ev_voluntary')],
}


def load_cond(root, c):
    d = os.path.join(root, c, 'npz')
    return load_sessions(d) if os.path.isdir(d) and glob.glob(d + '/*.npz') else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default='data/v5_train/npz'); ap.add_argument('--matrix', default='data/v5_matrix')
    ap.add_argument('--mamba', default='results_v5_ep60/GraphMamba_calib_ep60'); ap.add_argument('--out', default='results_gate2')
    ap.add_argument('--noise', type=float, nargs='+', default=[0.0, 0.25, 0.5, 1.0]); ap.add_argument('--seed', type=int, default=123)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    import time; T0 = time.time(); lg_ = lambda m: print(f'[{time.time()-T0:.0f}s] {m}', flush=True)
    tr_all = load_sessions(a.train); lg_('training loaded'); flat = [s for s in tr_all if s.scenario.startswith('flat')]
    # GBM
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    nm = Normalizer('calib').fit(tr_all)
    Xtr = np.concatenate([nm.transform(s) for s in tr_all]); ytr = np.concatenate([s.fat_state for s in tr_all]); Ftr = np.concatenate([s.F for s in tr_all])
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0).fit(Xtr, ytr > 0.5)
    reg = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, random_state=0).fit(Xtr, Ftr)
    clock = ClockCurve(tr_all); clock_or = ClockCurve([s for s in flat if not s.fatigue_off]); print('gbm and clock ready', flush=True)
    # Mamba
    lg = json.load(open(os.path.join(a.mamba, 'log.json')))['args'] if os.path.exists(os.path.join(a.mamba, 'log.json')) else None
    folds = make_folds([s.subject for s in tr_all], 5); idx = torch.from_numpy(node_index()); mm = torch.from_numpy(modality_mask('both'))
    mods = []
    for k, ts in enumerate(folds):
        norm = Normalizer('calib').fit([s for s in tr_all if s.subject not in ts]); m = build('GraphMamba')
        m.load_state_dict(torch.load(os.path.join(a.mamba, f'fold{k}.pt'), map_location='cpu')); m.eval(); mods.append((norm, m))

    def predict(s, sigma, rng):
        out = {}
        p, f = clock.predict(s.t_end); out['clock'] = (p, f); out['clock_or'] = clock_or.predict(s.t_end)
        x = nm.transform(s)
        if sigma > 0: x = x + sigma * rng.standard_normal(x.shape).astype(np.float32)
        out['gbm'] = (clf.predict_proba(x)[:, 1], np.clip(reg.predict(x), 0, 1))
        P, Fh = [], []
        for norm, m in mods:
            it = Item(s, norm)
            if sigma > 0: it.x = it.x + sigma * torch.from_numpy(rng.standard_normal(tuple(it.x.shape)).astype(np.float32))
            with torch.no_grad(): o = forward(m, collate([it])['x'], idx, mm)
            P.append(torch.sigmoid(o['fat'])[0].numpy()); Fh.append(o['F'][0].numpy())
        out['mamba'] = (np.mean(P, 0), np.mean(Fh, 0))
        return out

    cache = {}; res = {}
    def get(c, sigma):
        key = (c, sigma)
        if key in cache: return cache[key]
        lg_(f'condition {c} sigma {sigma}'); S = load_cond(a.matrix, c); rng = np.random.default_rng(a.seed + int(1000 * sigma))
        pr = {m: {} for m in ('clock', 'clock_or', 'gbm', 'mamba')}
        for s in S:
            o = predict(s, sigma, rng); print('  ', c, s.name, sigma, flush=True)
            for m in pr: pr[m][s.name] = o[m]
        cache[key] = (S, pr); return cache[key]

    for axis, cells in AXES.items():
        for lev, cf, cc in cells:
            for sigma in (a.noise if axis == 'scale' else [0.0]):
                Sf, Pf = get(cf, sigma); Sc, Pc = get(cc, sigma)
                if axis == 'confounder':  # event axis: only the shared 4 subjects (100-103), so that the levels are comparable
                    keep = lambda S: [s for s in S if int(str(s.subject).lstrip('S')) <= 103] if str(S[0].subject).lstrip('S').isdigit() else S
                    Sf = keep(Sf) if Sf else Sf; Sc = keep(Sc) if Sc else Sc
                if axis == 'confounder':
                    ok = ('S100_', 'S101_', 'S102_', 'S103_'); keep = lambda n: n.startswith(ok)
                    Sf = [s for s in Sf if keep(s.name)]; Sc = [s for s in Sc if keep(s.name)]; Pf = {k: v for k, v in Pf.items()}
                if not Sf: continue
                for m in ('clock', 'clock_or', 'gbm', 'mamba'):
                    pr = {**Pf[m], **Pc[m]}
                    r = cell_metrics(Sf + Sc, pr); r.update(axis=axis, level=lev, noise=sigma, model=m)
                    res[f'{axis}|{lev}|{sigma}|{m}'] = r
        print(axis, 'done', flush=True)
    json.dump(res, open(os.path.join(a.out, 'map.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
