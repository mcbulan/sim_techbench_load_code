"""Level based fatigue alarm (none / mild / moderate / high).

Produces an ordered level with hysteresis from the continuous F_hat estimate. The thresholds are fixed in advance
without looking at the data: (0.20, 0.35, 0.50) for the true F. For the compression of F_hat on the prediction side
(at most about 0.5) a linear correction a*F_hat+b is fitted by least squares from the fatigue sessions of the other subjects,
leaving the test subject OUT (LOSO).

Usage:
  python level_alarm.py --models GraphMamba_calib TCN_Attn_calib --out results/level_alarm
"""
import argparse, glob, json, os
import numpy as np

LEVEL_EDGES = (0.20, 0.35, 0.50)       # level boundaries fixed in advance for the true F
LEVEL_NAMES = ['none', 'mild', 'moderate', 'high']
ALPHA = 0.3        # EMA coefficient (same as the binary alarm)
N_UP = 3           # consecutive windows to move up a level (7.5 s)
N_DOWN = 4         # consecutive windows to move down a level
MARGIN = 0.03      # hysteresis margin for the downward transition
HOP = 2.5
FAT_SCEN = ('flat_fat_default', 'flat_fat_voluntary', 'uphill_fat_default')


def true_level(F, edges=LEVEL_EDGES):
    return np.digitize(F, edges).astype(int)


def ema(x, a=ALPHA):
    out = np.zeros_like(x, dtype=float); s = x[0]
    for i, v in enumerate(x):
        s = v if i == 0 else a * v + (1 - a) * s
        out[i] = s
    return out


def level_stream(f, edges=LEVEL_EDGES, n_up=N_UP, n_down=N_DOWN, margin=MARGIN):
    """Level stream with hysteresis. f: corrected and smoothed fatigue estimate."""
    lv, up, down = 0, 0, 0
    out = np.zeros(len(f), int)
    for i, v in enumerate(f):
        tgt_up = int(np.digitize(v, edges))
        tgt_dn = int(np.digitize(v + margin, edges))
        if tgt_up > lv:
            up += 1; down = 0
            if up >= n_up:
                lv = tgt_up; up = 0
        elif tgt_dn < lv:
            down += 1; up = 0
            if down >= n_down:
                lv = tgt_dn; down = 0
        else:
            up = down = 0
        out[i] = lv
    return out


def load(folder):
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, 'preds', '*.npz'))):
        d = np.load(f, allow_pickle=True)
        rows.append(dict(subject=int(d['subject']), scenario=str(d['scenario']),
                         F=d['F'].astype(float), Fh=d['F_hat'].astype(float),
                         t=d['t_end'].astype(float)))
    return rows


def fit_calib(rows):
    x = np.concatenate([ema(r['Fh']) for r in rows if r['scenario'] in FAT_SCEN])
    y = np.concatenate([r['F'] for r in rows if r['scenario'] in FAT_SCEN])
    A = np.c_[x, np.ones_like(x)]
    a, b = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(a), float(b)


def first_cross(lvl, k):
    idx = np.where(lvl >= k)[0]
    return int(idx[0]) if len(idx) else None


def evaluate(rows, calibrate=True):
    subs = sorted({r['subject'] for r in rows})
    ytrue, ypred, delays, fa = [], [], {1: [], 2: [], 3: []}, []
    miss = {1: 0, 2: 0, 3: 0}; n_cross = {1: 0, 2: 0, 3: 0}
    ctrl_time_alarm, ctrl_time = 0, 0
    for s in subs:
        train = [r for r in rows if r['subject'] != s]
        a, b = fit_calib(train) if calibrate else (1.0, 0.0)
        for r in [r for r in rows if r['subject'] == s]:
            f = np.clip(a * ema(r['Fh']) + b, 0, 1)
            pl = level_stream(f)
            tl = true_level(r['F'])
            if r['scenario'] in FAT_SCEN:
                ytrue.append(tl); ypred.append(pl)
                for k in (1, 2, 3):
                    ct = first_cross(tl, k)
                    if ct is None: continue
                    n_cross[k] += 1
                    cp = first_cross(pl, k)
                    if cp is None: miss[k] += 1
                    else: delays[k].append((cp - ct) * HOP)
            else:
                ctrl_time += len(pl); ctrl_time_alarm += int((pl >= 1).sum())
                fa.append(int((pl >= 1).any()))
    yt = np.concatenate(ytrue); yp = np.concatenate(ypred)
    cm = np.zeros((4, 4), int)
    for t, p in zip(yt, yp): cm[t, p] += 1
    # quadratically weighted kappa
    w = (np.arange(4)[:, None] - np.arange(4)[None]) ** 2 / 9.0
    E = np.outer(cm.sum(1), cm.sum(0)) / cm.sum()
    kappa = 1 - (w * cm).sum() / (w * E).sum()
    rep = dict(
        n_windows=int(len(yt)), acc_exact=float((yt == yp).mean()),
        acc_within1=float((abs(yt - yp) <= 1).mean()), mae_level=float(abs(yt - yp).mean()),
        qw_kappa=float(kappa), confusion=cm.tolist(),
        delay_s={k: (dict(median=float(np.median(v)), q25=float(np.percentile(v, 25)),
                          q75=float(np.percentile(v, 75)), n=len(v)) if v else None)
                 for k, v in delays.items()},
        miss_rate={k: (miss[k] / n_cross[k] if n_cross[k] else None) for k in miss},
        control_session_false_alarm=float(np.mean(fa)) if fa else None,
        control_time_in_alarm=float(ctrl_time_alarm / max(ctrl_time, 1)))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--out', default='results/level_alarm')
    ap.add_argument('--no_calib', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    allrep = {}
    for m in a.models:
        rows = load(os.path.join(a.results, m))
        allrep[m] = evaluate(rows, calibrate=not a.no_calib)
        r = allrep[m]
        print(f"{m}: accuracy {r['acc_exact']:.3f}, +-1 level {r['acc_within1']:.3f}, "
              f"MAE {r['mae_level']:.3f}, kappa {r['qw_kappa']:.3f}, "
              f"control false alarm sessions {r['control_session_false_alarm']}")
    json.dump(allrep, open(os.path.join(a.out, 'level_alarm.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
