"""Test bench metrics. Assist on/off state and unnecessary assist time.

Definitions (fixed, not tuned on the test set):
  - Assist state: p_fat -> EMA (alpha 0.3) -> on if EMA >= THETA, off if EMA < THETA_LOW (hysteresis).
  - Unnecessary assist time: fraction of time the assist stays on while the true fatigue state is 0 (F < ONSET_F).
  - Missed assist time: fraction of time the assist stays off while the true fatigue state is 1.
These metrics are open loop. The estimator feeds the controller, the controller is not closed.
"""
import numpy as np
from evaluate import ema, ALPHA, THETA, THETA_LOW, HOP, session_alarm_stats


def assist_state(p, theta=THETA, low=THETA_LOW, alpha=ALPHA):
    e = ema(p, alpha); on = np.zeros(len(e), bool); s = False
    for i, v in enumerate(e):
        if not s and v >= theta: s = True
        elif s and v < low: s = False
        on[i] = s
    return on


def assist_metrics(p, fat_state):
    on = assist_state(p); y = np.asarray(fat_state) > 0.5
    fresh = ~y
    unnec = float(on[fresh].mean()) if fresh.any() else np.nan     # unnecessary assist fraction within the fresh period
    miss = float((~on[y]).mean()) if y.any() else np.nan            # fraction of the fatigued period with assist off
    return dict(unnec_frac=unnec, unnec_s=float(on[fresh].sum() * HOP), miss_frac=miss)


def cell_metrics(sessions, preds):
    """sessions: list of Session, preds: {name: (p_fat, F_hat)}. Returns a summary dict (fatigued and control sessions are reported separately)."""
    from evaluate import roc_auc_score
    fat = [s for s in sessions if not s.fatigue_off and s.onset_t > 0]
    ctr = [s for s in sessions if s.fatigue_off or s.onset_t <= 0]
    det, lat, fa_ctrl, un, un_c, ms, mae, ys, ps = [], [], [], [], [], [], [], [], []
    for s in fat:
        p, f = preds[s.name]
        st = session_alarm_stats(dict(p_fat=p, t_end=s.t_end, onset_t=s.onset_t, fatigue_off=int(s.fatigue_off)))
        det.append(st['det']); 
        if st['det']: lat.append(st['lat'])
        am = assist_metrics(p, s.fat_state); un.append(am['unnec_frac']); ms.append(am['miss_frac'])
        mae.append(float(np.abs(f - s.F).mean())); ys.append(s.fat_state); ps.append(p)
    for s in ctr:
        p, f = preds[s.name]
        st = session_alarm_stats(dict(p_fat=p, t_end=s.t_end, onset_t=s.onset_t, fatigue_off=int(s.fatigue_off)))
        fa_ctrl.append(st['false'] > 0); un_c.append(float(assist_state(p).mean()))
    out = dict(n_fat=len(fat), n_ctrl=len(ctr),
               detect=float(np.mean(det)) if det else np.nan,
               lat_med=float(np.median(lat)) if lat else np.nan,
               F_mae=float(np.mean(mae)) if mae else np.nan,
               unnec_frac=float(np.nanmean(un)) if un else np.nan,
               miss_frac=float(np.nanmean(ms)) if ms else np.nan,
               fa_ctrl=float(np.mean(fa_ctrl)) if fa_ctrl else np.nan,
               assist_on_ctrl=float(np.mean(un_c)) if un_c else np.nan)
    if ys: out['auroc'] = roc_auc_score(np.concatenate(ys), np.concatenate(ps))
    return out
