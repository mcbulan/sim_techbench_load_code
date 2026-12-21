"""v5 evaluation: A-F experiment matrix, effect family exclusion test, E rest tracking, F sensor corruption.

Usage:
  python eval_v5.py --train_data data/v5_train/npz --results results_v5/MambaOnly_calib       --matrix data/v5_matrix --out val/v5_eval_MambaOnly_calib

Notes:
  - Training was done only on data/v5_train, the matrix and exclusion sessions (subjects 100-107) are never seen in training.
  - Fold models are ensembled (mean of p_fat and F_hat). Normalization is built from the training sessions of each fold.
  - The level correction (a*F_hat+b) is fitted from the training LOSO predictions (results/<model>/preds), the matrix data is not looked at.
  - Exclusion test: the model is trained with the full effect set. In the test session one effect family is neutralized, the true F stays the same.
Output: <out>.json and <out>.md
"""
import argparse, glob, json, os, pickle
import numpy as np
import torch

from data import load_sessions, Normalizer, Item, collate, node_index, modality_mask
from models import build
from train import make_folds, forward
from evaluate import roc_auc_score, session_alarm_stats
import level_alarm as LA
from robustness import perturb

PERT = [('noise', 0.5), ('emg_drop', 8), ('imu_drop', 4), ('emg_drift', 1.0), ('imu_bias', 1.0)]


def predict(args, sessions_by_set):
    """Fold ensemble p_fat and F_hat for each session. Also for the corrupted variants for D_high."""
    a = json.load(open(os.path.join(args.results, 'log.json')))['args']
    tr_all = load_sessions(args.train_data)
    folds = make_folds([s.subject for s in tr_all], a['folds'])
    idx = torch.from_numpy(node_index())
    mmask = torch.from_numpy(modality_mask(a['modality']))
    allsess = [s for ss in sessions_by_set.values() for s in ss]
    P = {s.name: dict(p=[], F=[]) for s in allsess}
    PP = {(s.name, c): dict(p=[], F=[]) for s in sessions_by_set.get('D_high', []) for c in PERT}
    for k, ts in enumerate(folds):
        tr = [s for s in tr_all if s.subject not in ts]
        if a.get('train_exclude'):
            tr = [s for s in tr if a['train_exclude'] not in s.scenario]
        norm = Normalizer(a['norm']).fit(tr)
        fp = os.path.join(args.results, f'fold{k}.pt')
        if not os.path.exists(fp):
            continue
        model = build(a['model']); model.load_state_dict(torch.load(fp, map_location='cpu')); model.eval()
        for s in allsess:
            it = Item(s, norm)
            with torch.no_grad():
                o = forward(model, collate([it])['x'], idx, mmask)
            P[s.name]['p'].append(torch.sigmoid(o['fat'])[0].numpy()); P[s.name]['F'].append(o['F'][0].numpy())
        for s in sessions_by_set.get('D_high', []):
            it = Item(s, norm)
            for c in PERT:
                rng = np.random.default_rng(args.seed + 100 * k + s.subject)
                it2 = Item(s, norm); it2.x = perturb(it.x, c[0], c[1], rng)
                with torch.no_grad():
                    o = forward(model, collate([it2])['x'], idx, mmask)
                PP[(s.name, c)]['p'].append(torch.sigmoid(o['fat'])[0].numpy()); PP[(s.name, c)]['F'].append(o['F'][0].numpy())
        print('fold', k, 'done', flush=True)
    out = {n: dict(p=np.mean(v['p'], 0), Fh=np.mean(v['F'], 0)) for n, v in P.items()}
    outp = {k: dict(p=np.mean(v['p'], 0), Fh=np.mean(v['F'], 0)) for k, v in PP.items()}
    return out, outp


def sess_stats(s, p, Fh, ab):
    d = dict(p_fat=p, t_end=s.t_end, onset_t=s.onset_t, fatigue_off=int(s.fatigue_off))
    st = session_alarm_stats(d)
    f = np.clip(ab[0] * LA.ema(Fh) + ab[1], 0, 1)
    pl = LA.level_stream(f); tl = LA.true_level(s.F)
    st.update(t_end=s.t_end, y=s.fat_state, p=p, F=s.F, Fh=Fh, Fc=f, pl=pl, tl=tl, name=s.name, subject=s.subject)
    return st


def summarize(sel):
    out = dict(n=len(sel))
    y = np.concatenate([x['y'] for x in sel]); p = np.concatenate([x['p'] for x in sel])
    out['auroc'] = float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else None
    fat = [x for x in sel if x['has_fat']]
    out['detect'] = float(np.mean([x['det'] for x in fat])) if fat else None
    lat = [x['lat'] for x in fat if x['det']]
    out['lat_med'] = float(np.median(lat)) if lat else None
    out['false_alarm_sess'] = float(np.mean([x['false'] > 0 for x in sel]))
    F = np.concatenate([x['F'] for x in sel]); Fc = np.concatenate([x['Fc'] for x in sel])
    out['F_mae'] = float(np.abs(F - Fc).mean())
    out['F_final_true'] = float(np.mean([x['F'][-1] for x in sel]))
    out['F_final_hat'] = float(np.mean([x['Fc'][-1] for x in sel]))
    tl = np.concatenate([x['tl'] for x in sel]); pl = np.concatenate([x['pl'] for x in sel])
    out['level_exact'] = float((tl == pl).mean()); out['level_within1'] = float((abs(tl - pl) <= 1).mean())
    out['level_mae'] = float(abs(tl - pl).mean())
    out['high_recall'] = float((pl[tl == 3] == 3).mean()) if (tl == 3).any() else None
    out['frac_true_high'] = float((tl == 3).mean())
    return out


def rest_stats(sel):
    rows = []
    for x in sel:
        F = x['F']; dF = np.diff(F)
        j = int(np.argmin(dF))
        if dF[j] > -0.05:
            rows.append(dict(name=x['name'], found=False)); continue
        i0 = j + 1
        pre = slice(max(0, i0 - 6), i0); post = slice(i0, min(len(F), i0 + 6))
        rows.append(dict(name=x['name'], found=True, t_rest=float(x['F'].shape[0] and 0), idx=i0,
                         F_pre=float(F[pre].mean()), F_post=float(F[post].mean()),
                         Fh_pre=float(x['Fc'][pre].mean()), Fh_post=float(x['Fc'][post].mean()),
                         Fh_end=float(x['Fc'][-1]), F_end=float(F[-1])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_data', default='data/v5_train/npz')
    ap.add_argument('--results', required=True)
    ap.add_argument('--matrix', default='data/v5_matrix')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=123)
    ap.add_argument('--cache', default=None)
    args = ap.parse_args()
    torch.set_num_threads(2)
    conds = sorted(d for d in os.listdir(args.matrix) if os.path.isdir(os.path.join(args.matrix, d, 'npz')))
    sets = {c: load_sessions(os.path.join(args.matrix, c, 'npz')) for c in conds}
    cache = args.cache or args.out + '_pred.pkl'
    if os.path.exists(cache):
        P, PP = pickle.load(open(cache, 'rb'))
    else:
        P, PP = predict(args, sets); pickle.dump((P, PP), open(cache, 'wb'))
    rows = LA.load(args.results)
    ab = LA.fit_calib(rows)
    print('correction a,b =', ab)
    stats = {c: [sess_stats(s, P[s.name]['p'], P[s.name]['Fh'], ab) for s in sets[c]] for c in conds}
    res = dict(calib=ab, cond={c: summarize(v) for c, v in stats.items() if c != 'A_none'})
    # A_none: false alarms and level only
    if 'A_none' in stats:
        a0 = stats['A_none']
        res['cond']['A_none'] = dict(n=len(a0), false_alarm_sess=float(np.mean([x['false'] > 0 for x in a0])),
                                      time_in_alarm=float(np.mean([np.mean(x['pl'] >= 1) for x in a0])),
                                      p_mean=float(np.mean([x['p'].mean() for x in a0])),
                                      F_hat_max=float(np.mean([x['Fc'].max() for x in a0])))
    # exclusion: paired difference with D_high
    if 'D_high' in stats:
        base = {x['subject']: x for x in stats['D_high']}
        res['excl'] = {}
        for c in conds:
            if not c.startswith('X_'): continue
            sm = summarize(stats[c])
            dF = [x['Fc'][-1] - base[x['subject']]['Fc'][-1] for x in stats[c] if x['subject'] in base]
            dp = [x['p'].mean() - base[x['subject']]['p'].mean() for x in stats[c] if x['subject'] in base]
            sm['dF_hat_final_vs_D'] = float(np.mean(dF)); sm['dp_mean_vs_D'] = float(np.mean(dp))
            res['excl'][c] = sm
    if 'E_rest' in stats:
        res['rest'] = rest_stats(stats['E_rest'])
    # F condition: sensor corruption
    if PP:
        res['sensor'] = {}
        for c in PERT:
            sel = []
            for s in sets['D_high']:
                v = PP[(s.name, c)]; sel.append(sess_stats(s, v['p'], v['Fh'], ab))
            res['sensor'][f'{c[0]}:{c[1]}'] = summarize(sel)
    # time traces (for the figure)
    tr = {c: [dict(name=x['name'], t_end=x['t_end'], F=x['F'], Fc=x['Fc'], p=x['p'], pl=x['pl'], tl=x['tl']) for x in v]
          for c, v in stats.items() if c in ('A_none', 'D_high', 'E_rest', 'B_low')}
    pickle.dump(tr, open(args.out + '_traces.pkl', 'wb'))
    json.dump(res, open(args.out + '.json', 'w'), indent=1, default=float)
    # short md
    L = ['| Condition | n | AUROC | Detection | Latency med. (s) | F MAE | Level acc. | Level MAE | High recall |', '|---|---|---|---|---|---|---|---|---|']
    f = lambda v, n=3: 'NA' if v is None else f'{v:.{n}f}'
    for c, r in res['cond'].items():
        if c == 'A_none': continue
        L.append(f"| {c} | {r['n']} | {f(r['auroc'])} | {f(r['detect'], 2)} | {f(r['lat_med'], 1)} | {f(r['F_mae'])} | {f(r['level_exact'])} | {f(r['level_mae'])} | {f(r['high_recall'], 2)} |")
    open(args.out + '.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    if 'A_none' in res['cond']: print('A_none', res['cond']['A_none'])


if __name__ == '__main__':
    main()
