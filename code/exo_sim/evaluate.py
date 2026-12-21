"""Alarm logic, metrics, and real time monitoring plots from the test predictions.

Alarm logic (fixed, not tuned on the test set):
  p_fat -> exponential average (EMA, alpha=0.3) -> N=4 consecutive windows (10 s) above threshold THETA=0.5 -> "fatigue onset"
  Hysteresis: the alarm is re-armed when EMA < THETA_LOW=0.35.
Metrics:
  detection rate, latency (alarm - F=0.2 onset), false alarm (control sessions and more than 20 s before onset),
  window AUROC / F1, F MAE, +60 s forecast MAE, cause class macro F1, pose R2.
Usage:
  python evaluate.py --results results/GraphMamba_calib results/LSTM_calib ... --out results/summary
  python evaluate.py --results results/GraphMamba_calib --plot S003_flat_fat_default --out results/monitor
"""
import argparse
import glob
import json
import os
import numpy as np


def roc_auc_score(y, p):
    """Rank based AUROC (without a sklearn dependency)."""
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, float)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float('nan')
    order = np.argsort(p, kind='mergesort')
    ps = p[order]
    ranks = np.empty(len(p))
    i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and ps[j + 1] == ps[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def f1_score(y, pred, average='binary'):
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    labs = [1] if average == 'binary' else sorted(set(y.tolist()) | set(pred.tolist()))
    fs = []
    for c in labs:
        tp = float(((y == c) & (pred == c)).sum())
        fp = float(((y != c) & (pred == c)).sum())
        fn = float(((y == c) & (pred != c)).sum())
        fs.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
    return float(np.mean(fs))


def confusion_matrix(y, pred, labels):
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    return np.array([[int(((y == a) & (pred == b)).sum()) for b in labels] for a in labels])

ALPHA, THETA, THETA_LOW, NCONS = 0.3, 0.5, 0.35, 4
EARLY_TOL = 20.0      # early alarms up to this many seconds before onset count as detections (fatigue lead)
HOP = 2.5


def ema(p, a=ALPHA):
    out = np.zeros_like(p)
    s = p[0]
    for i, v in enumerate(p):
        s = a * v + (1 - a) * s if i else v
        out[i] = s
    return out


def alarms(p, theta=THETA, low=THETA_LOW, n=NCONS, alpha=ALPHA):
    """Returns the alarm window indices (with hysteresis)."""
    e = ema(p, alpha)
    out, run, armed = [], 0, True
    for i, v in enumerate(e):
        if armed:
            run = run + 1 if v >= theta else 0
            if run >= n:
                out.append(i)
                armed, run = False, 0
        elif v < low:
            armed = True
    return out, e


def load_preds(folder):
    P = {}
    for f in sorted(glob.glob(os.path.join(folder, 'preds', '*.npz'))):
        d = np.load(f, allow_pickle=True)
        P[os.path.basename(f)[:-4]] = {k: d[k] for k in d.files}
    return P


def session_alarm_stats(d, theta=THETA, n=NCONS, alpha=ALPHA):
    idx, e = alarms(d['p_fat'], theta, THETA_LOW, n, alpha)
    t = d['t_end']
    times = [float(t[i]) for i in idx]
    onset = float(d['onset_t'])
    has_fat = (not int(d['fatigue_off'])) and onset > 0
    res = dict(has_fat=has_fat, times=times, onset=onset, ema=e)
    if has_fat:
        true_det = [x for x in times if x >= onset - EARLY_TOL]
        early = [x for x in times if x < onset - EARLY_TOL]
        res['det'] = len(true_det) > 0
        res['lat'] = true_det[0] - onset if true_det else np.nan
        res['false'] = len(early)
    else:
        res['det'] = False
        res['lat'] = np.nan
        res['false'] = len(times)
    res['dur_h'] = float(t[-1]) / 3600.0
    return res


def evaluate(P, theta=THETA, n=NCONS, alpha=ALPHA):
    keys = sorted(P)
    pf = np.concatenate([P[k]['p_fat'] for k in keys])
    yf = np.concatenate([P[k]['fat_state'] for k in keys])
    Fh = np.concatenate([P[k]['F_hat'] for k in keys])
    F = np.concatenate([P[k]['F'] for k in keys])
    fm = np.concatenate([P[k]['fore_mask'] for k in keys]) > 0
    Ffh = np.concatenate([P[k]['Ff_hat'] for k in keys])
    Ff = np.concatenate([P[k]['F_fore'] for k in keys])
    cp = np.concatenate([P[k]['cause_prob'] for k in keys])
    cy = np.concatenate([P[k]['cause'] for k in keys])
    ev = np.concatenate([P[k]['evtype'] for k in keys])
    m = dict(n_sessions=len(keys), n_windows=len(pf))
    m['auroc'] = float(roc_auc_score(yf, pf)) if 0 < yf.mean() < 1 else np.nan
    m['f1'] = float(f1_score(yf, pf >= 0.5))
    m['F_mae'] = float(np.abs(Fh - F).mean())
    m['Ffore_mae'] = float(np.abs(Ffh[fm] - Ff[fm]).mean()) if fm.any() else np.nan
    pc = cp.argmax(1)
    m['cause_macro_f1'] = float(f1_score(cy, pc, average='macro'))
    m['cause_conf'] = confusion_matrix(cy, pc, labels=[0, 1, 2]).tolist()
    # window level: false positive rate for non fatigue permanent changes (voluntary/other)
    pw = pf >= 0.5
    conf = (cy == 2) & (yf == 0)
    m['fpr_window_persistent_nonfatigue'] = float(pw[conf].mean()) if conf.any() else np.nan
    m['fpr_window_transient_nonfatigue'] = float(pw[(cy == 1) & (yf == 0)].mean()) if ((cy == 1) & (yf == 0)).any() else np.nan
    m['fpr_window_none_nonfatigue'] = float(pw[(cy == 0) & (yf == 0)].mean())
    # pose R2 (z score space, masked)
    ph = np.concatenate([P[k]['pose_hat'] for k in keys])
    pt = np.concatenate([P[k]['pose_true'] for k in keys])
    pm = np.concatenate([P[k]['pmask'] for k in keys])
    r2 = []
    for node in range(5):
        for c in range(3):
            mm = pm[:, node, c] > 0
            if mm.sum() > 10:
                v = pt[mm, node, c]
                r2.append(1 - ((ph[mm, node, c] - v) ** 2).sum() / (((v - v.mean()) ** 2).sum() + 1e-9))
    m['pose_r2_mean'] = float(np.mean(r2))
    # session level alarm
    st = {k: session_alarm_stats(P[k], theta, n, alpha) for k in keys}
    fat_s = [k for k in keys if st[k]['has_fat']]
    ctl_s = [k for k in keys if not st[k]['has_fat']]
    m['n_fatigue_sessions'] = len(fat_s)
    m['n_control_sessions'] = len(ctl_s)
    m['detect_rate'] = float(np.mean([st[k]['det'] for k in fat_s])) if fat_s else np.nan
    lats = np.array([st[k]['lat'] for k in fat_s if st[k]['det']])
    m['latency_median_s'] = float(np.median(lats)) if len(lats) else np.nan
    m['latency_iqr_s'] = [float(np.percentile(lats, 25)), float(np.percentile(lats, 75))] if len(lats) else None
    m['false_alarm_ctrl_session_rate'] = float(np.mean([st[k]['false'] > 0 for k in ctl_s])) if ctl_s else np.nan
    m['false_alarm_ctrl_per_hour'] = float(sum(st[k]['false'] for k in ctl_s) / max(sum(st[k]['dur_h'] for k in ctl_s), 1e-9)) if ctl_s else np.nan
    m['false_early_fat_sessions'] = float(np.mean([st[k]['false'] > 0 for k in fat_s])) if fat_s else np.nan
    vol = [k for k in ctl_s if 'voluntary' in k]
    m['false_alarm_voluntary_ctrl_rate'] = float(np.mean([st[k]['false'] > 0 for k in vol])) if vol else np.nan
    # scenario breakdown
    scen = {}
    for k in keys:
        sc = str(P[k]['scenario'])
        scen.setdefault(sc, []).append(k)
    m['by_scenario'] = {}
    for sc, ks in scen.items():
        y = np.concatenate([P[k]['fat_state'] for k in ks])
        p = np.concatenate([P[k]['p_fat'] for k in ks])
        d = dict(n=len(ks), auroc=float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else np.nan,
                 alarm_rate=float(np.mean([len(st[k]['times']) > 0 for k in ks])),
                 detect_rate=float(np.mean([st[k]['det'] for k in ks if st[k]['has_fat']])) if any(st[k]['has_fat'] for k in ks) else np.nan,
                 latency_median_s=float(np.nanmedian([st[k]['lat'] for k in ks if st[k]['has_fat'] and st[k]['det']])) if any(st[k]['det'] for k in ks) else np.nan)
        m['by_scenario'][sc] = d
    return m, st


def fmt(x, p=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '-'
    return f'{x:.{p}f}'


def summary_table(rows):
    """rows: [(name, metric)] -> Markdown table."""
    h = ['Model', 'Param', 'AUROC', 'F1', 'F MAE', '+60 s MAE', 'Detect', 'Latency med. (s)', 'FA ctrl/h',
         'FA voluntary', 'Cause F1', 'Pose R2']
    out = ['| ' + ' | '.join(h) + ' |', '|' + '---|' * len(h)]
    for name, m, par in rows:
        out.append('| ' + ' | '.join([name, str(par), fmt(m['auroc']), fmt(m['f1']), fmt(m['F_mae'], 3), fmt(m['Ffore_mae'], 3),
                                      fmt(m['detect_rate']), fmt(m['latency_median_s'], 1), fmt(m['false_alarm_ctrl_per_hour'], 1),
                                      fmt(m['false_alarm_voluntary_ctrl_rate']), fmt(m['cause_macro_f1']), fmt(m['pose_r2_mean'])]) + ' |')
    return '\n'.join(out)


def monitor_plot(d, st, path, title=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = d['t_end'] / 60.0
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    a = ax[0]
    a.plot(t, d['p_fat'], color='0.7', lw=1, label='p(fatigue) raw')
    a.plot(t, st['ema'], color='C0', lw=2, label='p(fatigue) EMA')
    a.axhline(THETA, color='C3', ls='--', lw=1, label=f'threshold {THETA}')
    a.plot(t, d['fat_state'], color='k', lw=1, ls=':', label='true state (F>=0.2)')
    for i, x in enumerate(st['times']):
        a.axvline(x / 60, color='C3', lw=2)
        a.annotate('Fatigue onset', (x / 60, 0.55), xytext=(5, 0), textcoords='offset points', color='C3', fontsize=10)
    if st['onset'] > 0 and st['has_fat']:
        a.axvline(st['onset'] / 60, color='k', lw=1, ls='--')
        a.annotate('true onset', (st['onset'] / 60, 0.95), xytext=(5, 0), textcoords='offset points', fontsize=9)
    a.set_ylabel('Fatigue probability')
    a.set_ylim(-0.05, 1.05)
    a.legend(loc='lower right', fontsize=8, ncol=2)
    for x in st['times']:
        a.annotate(f"t={x / 60:.1f} dk", (x / 60, 0.08), xytext=(5, 0), textcoords='offset points', color='C3', fontsize=9)
    a.set_title(title)
    a = ax[1]
    a.plot(t, d['F'], 'k', lw=1.5, label='F true')
    a.plot(t, d['F_hat'], 'C0', lw=1.5, label='F predicted (instant)')
    m = d['fore_mask'] > 0
    a.plot(t[m] + 1.0, d['Ff_hat'][m], 'C1', lw=1.2, label='F predicted (+60 s ahead)')
    a.plot(t[m] + 1.0, d['F_fore'][m], 'k', lw=0.8, ls=':', label='F true (+60 s)')
    a.set_ylabel('Fatigue level F')
    a.legend(fontsize=8, ncol=2)
    a = ax[2]
    cp = d['cause_prob']
    a.stackplot(t, cp[:, 0], cp[:, 1], cp[:, 2], colors=['0.85', 'C1', 'C2'], labels=['no event', 'transient event', 'persistent change'])
    a.plot(t, d['cause'] / 2.0, 'k', lw=1, ls=':')
    a.set_ylabel('Cause probability')
    a.legend(loc='upper left', fontsize=8, ncol=3)
    a = ax[3]
    psd, pmu = d['psd'], d['pmu']
    for node, c, lab, col in [(0, 1, 'arm swing ROM', 'C2'), (2, 1, 'hip ROM', 'C0'), (4, 0, 'trunk tilt', 'C3')]:
        yt = d['pose_true'][:, node, c] * psd[node, c] + pmu[node, c]
        yh = d['pose_hat'][:, node, c] * psd[node, c] + pmu[node, c]
        a.plot(t, yt, color=col, lw=1.5, label=lab + ' true')
        a.plot(t, yh, color=col, lw=1, ls='--', label=lab + ' predicted')
    a.set_ylabel('Angle (degrees)')
    a.set_xlabel('Time (min)')
    a.legend(fontsize=7, ncol=3)
    for x in ax:
        x.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


CAUSE_NAMES = ['no event', 'transient event', 'persistent change']


def stream_report(d, st, path):
    """Instant report: a numerical line for each window, and a result line at the alarm window (CSV + text)."""
    t = d['t_end']
    cp = d['cause_prob']
    lines = ['time_s,p_fatigue,p_ema,F_pred,F_pred_60s,cause,state']
    txt = []
    alarm_t = set(float(x) for x in st['times'])
    for i in range(len(t)):
        cause = CAUSE_NAMES[int(np.argmax(cp[i]))]
        flag = 'ALARM' if float(t[i]) in alarm_t else ''
        lines.append(f"{t[i]:.1f},{d['p_fat'][i]:.3f},{st['ema'][i]:.3f},{d['F_hat'][i]:.3f},{d['Ff_hat'][i]:.3f},{cause},{flag}")
        if flag or i % 8 == 0:
            msg = f"t={t[i]:6.1f} s  p={st['ema'][i]:.2f}  F={d['F_hat'][i]:.2f}  F(+60s)={d['Ff_hat'][i]:.2f}  cause={cause}"
            if flag:
                msg += '   >>> DONE: FATIGUE ONSET <<<'
            txt.append(msg)
    open(path + '.csv', 'w').write('\n'.join(lines) + '\n')
    open(path + '.txt', 'w').write('\n'.join(txt) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', nargs='+', required=True)
    ap.add_argument('--out', default='results/summary')
    ap.add_argument('--plot', nargs='*', default=[])
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    rows, allm = [], {}
    for r in a.results:
        P = load_preds(r)
        if not P:
            print('no prediction:', r)
            continue
        m, st = evaluate(P)
        name = os.path.basename(r.rstrip('/'))
        try:
            par = json.load(open(os.path.join(r, 'log.json')))['params']
        except Exception:
            par = '-'
        rows.append((name, m, par))
        allm[name] = m
        for s in a.plot:
            if s in P:
                monitor_plot(P[s], st[s], f'{a.out}_{name}_{s}.png', f'{name}  {s}')
                stream_report(P[s], st[s], f'{a.out}_{name}_{s}_stream')
    open(a.out + '.md', 'w').write(summary_table(rows) + '\n')
    json.dump(allm, open(a.out + '.json', 'w'), indent=1, default=lambda o: None if o is None else float(o))
    print(summary_table(rows))


if __name__ == '__main__':
    main()
