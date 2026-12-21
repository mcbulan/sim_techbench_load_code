"""Robustness test: sensor corruptions are applied to the test subjects with trained fold weights.

Usage: python robustness.py --data data/pilot_all/npz --results results/GraphMamba_calib --out results/robust_GraphMamba_calib
Corruptions (in normalized space, applied to test sessions only, never seen in training):
  clean, noise (sigma 0.25/0.5/1.0), emg_drop (k of 22 channels set to zero), imu_drop (k of 13 IMUs set to zero),
  emg_drift (linear drift on EMG features over the session), imu_bias (linear drift on IMU features)
Output: <out>.md and <out>.json

"""
import argparse, json, os
import numpy as np
import torch

from data import load_sessions, Normalizer, Item, collate, node_index, modality_mask
from models import build
from train import make_folds, forward
from evaluate import roc_auc_score, session_alarm_stats

IMU_COLS = 78   # 13 IMU x 6
EMG_COLS = 66   # 22 channels x 3


def perturb(x, kind, level, rng):
    """x: (T,146) normalized tensor. Returns a copy."""
    x = x.clone()
    T = x.shape[0]
    if kind == 'noise':
        x = x + level * torch.randn_like(x)
    elif kind == 'emg_drop':
        ch = rng.choice(22, int(level), replace=False)
        for c in ch:
            x[:, IMU_COLS + 3 * c: IMU_COLS + 3 * c + 3] = 0.0
    elif kind == 'imu_drop':
        ch = rng.choice(13, int(level), replace=False)
        for c in ch:
            x[:, 6 * c: 6 * c + 6] = 0.0
    elif kind == 'emg_drift':
        ramp = torch.linspace(0, 1, T)[:, None]
        sign = torch.from_numpy(rng.choice([-1.0, 1.0], EMG_COLS).astype(np.float32))[None]
        x[:, IMU_COLS:IMU_COLS + EMG_COLS] += level * ramp * sign
    elif kind == 'imu_bias':
        ramp = torch.linspace(0, 1, T)[:, None]
        sign = torch.from_numpy(rng.choice([-1.0, 1.0], IMU_COLS).astype(np.float32))[None]
        x[:, :IMU_COLS] += level * ramp * sign
    return x


CASES = [('clean', 0), ('noise', 0.25), ('noise', 0.5), ('noise', 1.0), ('emg_drop', 3), ('emg_drop', 8),
         ('imu_drop', 2), ('imu_drop', 4), ('emg_drift', 1.0), ('emg_drift', 2.0), ('imu_bias', 1.0), ('imu_bias', 2.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--results', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=123)
    ap.add_argument('--reps', type=int, default=2, help='number of repeats of the random corruption')
    args = ap.parse_args()
    torch.set_num_threads(1)
    lg = json.load(open(os.path.join(args.results, 'log.json')))
    a = lg['args']
    sessions = load_sessions(args.data)
    folds = make_folds([s.subject for s in sessions], a['folds'])
    idx = torch.from_numpy(node_index())
    mmask = torch.from_numpy(modality_mask(a['modality']))
    res = {c: dict(p=[], y=[], sess=[]) for c in CASES}
    for k, ts in enumerate(folds):
        tr = [s for s in sessions if s.subject not in ts]
        te = [s for s in sessions if s.subject in ts]
        norm = Normalizer(a['norm']).fit(tr)
        model = build(a['model'])
        model.load_state_dict(torch.load(os.path.join(args.results, f'fold{k}.pt'), map_location='cpu'))
        model.eval()
        for s in te:
            it = Item(s, norm)
            for c in CASES:
                reps = 1 if c[0] == 'clean' else args.reps
                for r in range(reps):
                    rng = np.random.default_rng(args.seed + 1000 * k + 10 * r + hash(s.name) % 97)
                    it2 = Item(s, norm)
                    it2.x = perturb(it.x, c[0], c[1], rng) if c[0] != 'clean' else it.x
                    with torch.no_grad():
                        o = forward(model, collate([it2])['x'], idx, mmask)
                    p = torch.sigmoid(o['fat'])[0].numpy()
                    d = dict(p_fat=p, t_end=s.t_end, onset_t=s.onset_t, fatigue_off=int(s.fatigue_off))
                    st = session_alarm_stats(d)
                    st['scenario'] = s.scenario
                    res[c]['p'].append(p); res[c]['y'].append(s.fat_state); res[c]['sess'].append(st)
        print('fold', k, 'done', flush=True)
    rows, js = [], {}
    for c in CASES:
        R = res[c]
        auc = float(roc_auc_score(np.concatenate(R['y']), np.concatenate(R['p'])))
        fat = [s for s in R['sess'] if s['has_fat']]
        ctr = [s for s in R['sess'] if not s['has_fat']]
        det = float(np.mean([s['det'] for s in fat])) if fat else np.nan
        lat = [s['lat'] for s in fat if s['det']]
        fa_h = float(sum(s['false'] for s in R['sess']) / max(sum(s['dur_h'] for s in R['sess']), 1e-9))
        fa_ctrl = float(np.mean([s['false'] > 0 for s in ctr])) if ctr else np.nan
        key = f"{c[0]}:{c[1]}"
        js[key] = dict(auroc=auc, detect=det, lat_med=float(np.median(lat)) if lat else np.nan, fa_per_h=fa_h, fa_ctrl_sess=fa_ctrl)
        rows.append(f"| {c[0]} | {c[1]} | {auc:.3f} | {det:.2f} | {js[key]['lat_med']:.1f} | {fa_h:.2f} | {fa_ctrl:.2f} |")
    md = [f"# Robustness test: {os.path.basename(args.results)}", "",
          "Each row shows a sensor corruption applied to the test subjects (unseen in training). The corruption level is in units of the normalized feature space.", "",
          "| Corruption | Level | AUROC | Detection rate | Latency med. (s) | False alarms/hour | False alarm rate in control sessions |",
          "|---|---|---|---|---|---|---|"] + rows
    open(args.out + '.md', 'w').write('\n'.join(md) + '\n')
    json.dump(js, open(args.out + '.json', 'w'), indent=1)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
