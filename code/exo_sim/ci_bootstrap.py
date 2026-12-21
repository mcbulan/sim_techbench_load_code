"""Session level confidence intervals (reviewer request): Wilson (detection rate), bootstrap (latency median, false alarms per hour),
paired bootstrap (difference between models). Same sessions, same alarm logic (evaluate.session_alarm_stats)."""
import json, numpy as np
from evaluate import load_preds, session_alarm_stats

R = 'results_v5_baselines/'
M = {'Constant': R + 'B0_constant', 'Clock': R + 'B1c_clock_cal', 'Scenario clock': R + 'B2c_scenario_clock_cal', 'Oracle label clock': R + 'B3_clock_oracle_label',
     'Boosting': R + 'B4_gbm_features', 'MDF threshold': R + 'B5_mdf_threshold', 'CUSUM MDF': R + 'B6_cusum_mdf', 'CUSUM sEMG': R + 'B7_cusum_emg',
     'State space': 'results_v5_ep60/MambaOnly_calib_ep60',
     'Mamba-only 30': 'results_v5/MambaOnly_calib', 'GraphMamba 30': 'results_v5/GraphMamba_calib', 'TCN 30': 'results_v5/TCN_Attn_calib',
     'LSTM 30': 'results_v5/LSTM_calib', 'Transformer 30': 'results_v5/Transformer_calib'}
rng = np.random.default_rng(0); B = 5000


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def stats(name):
    P = load_preds(M[name]); st = {k: session_alarm_stats(v) for k, v in P.items()}
    keys = sorted(st); fat = [k for k in keys if st[k]['has_fat']]; ctl = [k for k in keys if not st[k]['has_fat']]
    return st, fat, ctl


out, S = {}, {}
for nm in M:
    st, fat, ctl = stats(nm); S[nm] = (st, fat, ctl)
    det = np.array([st[k]['det'] for k in fat], float); lat = np.array([st[k]['lat'] for k in fat])
    fa = np.array([st[k]['false'] for k in ctl], float); hr = np.array([st[k]['dur_h'] for k in ctl])
    r = dict(n_fat=len(fat), k_det=int(det.sum()), det=float(det.mean()), det_ci=wilson(int(det.sum()), len(fat)))
    ok = ~np.isnan(lat)
    if ok.sum() > 1:
        bs = [np.median(rng.choice(lat[ok], ok.sum())) for _ in range(B)]
        r['lat_med'] = float(np.median(lat[ok])); r['lat_ci'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    idx = np.arange(len(ctl)); bs = []
    for _ in range(B):
        i = rng.choice(idx, len(idx)); bs.append(fa[i].sum() / hr[i].sum())
    r['fa_h'] = float(fa.sum() / hr.sum()); r['fa_ci'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    r['ctrl_sessions_with_alarm'] = int((fa > 0).sum()); r['n_ctrl'] = len(ctl)
    out[nm] = r


def paired(a, b):
    sa, fa_, _ = S[a]; sb, fb_, _ = S[b]; assert fa_ == fb_
    da = np.array([sa[k]['det'] for k in fa_], float); db = np.array([sb[k]['det'] for k in fa_], float)
    la = np.array([sa[k]['lat'] for k in fa_]); lb = np.array([sb[k]['lat'] for k in fa_])
    n = len(fa_); dd, ll, rr = [], [], []
    for _ in range(B):
        i = rng.choice(n, n); dd.append(da[i].mean() - db[i].mean())
        x, y = la[i], lb[i]; mx, my = x[~np.isnan(x)], y[~np.isnan(y)]
        if len(mx) and len(my): ll.append(np.median(mx) - np.median(my)); rr.append(np.median(mx) / max(np.median(my), 1e-9))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]
    return dict(det_diff=float(da.mean() - db.mean()), det_diff_ci=q(dd), lat_diff_ci=q(ll), lat_ratio_ci=q(rr),
                lat_ratio=float(np.nanmedian(la) / np.nanmedian(lb)))


out['paired'] = {k: paired(*k.split(' vs ')) for k in ['Clock vs Boosting', 'Boosting vs State space', 'MDF threshold vs Boosting', 'Mamba-only 30 vs GraphMamba 30',
                                                       'Mamba-only 30 vs LSTM 30', 'Mamba-only 30 vs TCN 30', 'Mamba-only 30 vs Transformer 30']}
json.dump(out, open(R + 'ci_summary.json', 'w'), indent=1)
for k, v in out.items():
    if k != 'paired': print(k, v['k_det'], '/', v['n_fat'], [round(x, 2) for x in v['det_ci']], 'lat', round(v.get('lat_med', float('nan')), 1), [round(x, 1) for x in v.get('lat_ci', [])], 'fa/h', round(v['fa_h'], 2), [round(x, 2) for x in v['fa_ci']], 'ctrl alarm', v['ctrl_sessions_with_alarm'], '/', v['n_ctrl'])
for k, v in out['paired'].items(): print(k, v)
