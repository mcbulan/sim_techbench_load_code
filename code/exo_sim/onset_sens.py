"""Onset threshold (F) sensitivity sweep and scenario specific false alarms in control sessions.
Evaluation only: predictions are fixed, and the onset time is recomputed from the F curve with different thresholds."""
import json, numpy as np, glob, os
from evaluate import load_preds, session_alarm_stats
R = 'results_v5_baselines/'
M = {'Clock': R+'B1c_clock_cal', 'Oracle label clock': R+'B3_clock_oracle_label', 'MDF threshold': R+'B5_mdf_threshold',
     'CUSUM sEMG': R+'B7_cusum_emg', 'Boosting': R+'B4_gbm_features', 'State space': 'results_v5_ep60/MambaOnly_calib_ep60'}
def wilson(k, n, z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return float(c-h), float(c+h)
out = {'onset_sens': {}, 'ctrl_by_scenario': {}}
for nm, path in M.items():
    P = load_preds(path); out['onset_sens'][nm] = {}
    for thr in [0.1, 0.2, 0.3]:
        det=[]; lat=[]; early=[]; ctrl_fa=0; ctrl_h=0; n_fat=0; chk=[]
        for k, d in P.items():
            d = dict(d); F = np.asarray(d['F']); t = np.asarray(d['t_end']); off = int(d['fatigue_off'])
            if off or float(d['onset_t']) <= 0:
                st = session_alarm_stats(d); ctrl_fa += st['false']; ctrl_h += st['dur_h']; continue
            i = np.where(F >= thr)[0]
            if len(i) == 0: continue
            if thr == 0.2: chk.append(abs(float(t[i[0]]) - float(d['onset_t'])))
            d['onset_t'] = float(t[i[0]]); st = session_alarm_stats(d); n_fat += 1
            det.append(st['det']); early.append(st['false'])
            if st['det']: lat.append(st['lat'])
        out['onset_sens'][nm][str(thr)] = dict(n=n_fat, k=int(sum(det)), det=float(np.mean(det)), ci=wilson(int(sum(det)), n_fat),
            lat_med=float(np.median(lat)) if lat else None, early_alarm_sessions=int(sum(1 for e in early if e>0)),
            fa_h_ctrl=float(ctrl_fa/ctrl_h), onset_match_max_diff_at_0p2=float(max(chk)) if chk else None)
    # control sessions by scenario / event
    by = {}
    for k, d in P.items():
        if int(d['fatigue_off']) or float(d['onset_t']) <= 0:
            st = session_alarm_stats(d); key = str(d['scenario'])
            by.setdefault(key, [0, 0.0, 0]); by[key][0] += st['false']; by[key][1] += st['dur_h']; by[key][2] += 1
    out['ctrl_by_scenario'][nm] = {k: dict(sessions=v[2], hours=round(v[1], 2), alarms=v[0], fa_h=round(v[0]/v[1], 2)) for k, v in by.items()}
json.dump(out, open('results_v22/onset_sens.json', 'w'), indent=1)
for nm in M:
    print(nm)
    for thr, r in out['onset_sens'][nm].items(): print('  F=%s n=%d det=%d (%.2f) CI[%.2f,%.2f] lat=%s early_sess=%d fa/h=%.1f chk=%s' % (thr, r['n'], r['k'], r['det'], *r['ci'], r['lat_med'] and round(r['lat_med']), r['early_alarm_sessions'], r['fa_h_ctrl'], r['onset_match_max_diff_at_0p2']))
    print('  ctrl:', out['ctrl_by_scenario'][nm])
