"""Predefined model selection rule (selection phase, on cross validation predictions).

Rule (fixed without looking at the data):
  1) Acceptable: detection rate >= --min_detect, false alarm rate in control sessions <= --fa_budget,
     AUROC >= best AUROC - --auroc_tol
  2) Among the acceptable models, the one with the lowest median alarm latency is taken as the reference
  3) Models whose latency is not worse than the reference by more than --lat_tie seconds count as "tied", and the one with the fewest parameters is chosen among them
  4) If no model is acceptable, no selection is made and this is reported
Usage:
  python select_model.py --results results_single/GraphMamba_calib results_single/MambaOnly_calib ... --out results_single/selection
Ablation models (imu, emg, novol) must not be given in the candidate list.

"""
import argparse, json, os
import numpy as np
from evaluate import load_preds, session_alarm_stats, roc_auc_score
from models import build


def n_params(name):
    m = build(name)
    return int(sum(p.numel() for p in m.parameters()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--min_detect', type=float, default=0.95)
    ap.add_argument('--fa_budget', type=float, default=0.10)
    ap.add_argument('--auroc_tol', type=float, default=0.01)
    ap.add_argument('--lat_tie', type=float, default=2.5)
    a = ap.parse_args()
    rows = []
    for r in a.results:
        P = load_preds(r)
        lg = json.load(open(os.path.join(r, 'log.json')))['args']
        st = [session_alarm_stats(d) for d in P.values()]
        y = np.concatenate([d['fat_state'] for d in P.values()])
        p = np.concatenate([d['p_fat'] for d in P.values()])
        fat = [s for s in st if s['has_fat']]
        ctr = [s for s in st if not s['has_fat']]
        lat = [s['lat'] for s in fat if s['det']]
        rows.append(dict(name=os.path.basename(r.rstrip('/')), model=lg['model'], params=n_params(lg['model']),
                         auroc=float(roc_auc_score(y, p)), detect=float(np.mean([s['det'] for s in fat])),
                         lat_med=float(np.median(lat)) if lat else float('nan'),
                         fa_ctrl=float(np.mean([s['false'] > 0 for s in ctr])) if ctr else float('nan')))
    best_auc = max(x['auroc'] for x in rows)
    for x in rows:
        x['admissible'] = bool(x['detect'] >= a.min_detect and x['fa_ctrl'] <= a.fa_budget and x['auroc'] >= best_auc - a.auroc_tol)
    adm = [x for x in rows if x['admissible'] and not np.isnan(x['lat_med'])]
    sel = None
    if adm:
        ref = min(x['lat_med'] for x in adm)
        tied = [x for x in adm if x['lat_med'] <= ref + a.lat_tie]
        sel = min(tied, key=lambda x: x['params'])
        for x in rows:
            x['tied'] = bool(x in tied)
    out = dict(rule=vars(a), candidates=rows, selected=sel['name'] if sel else None)
    json.dump(out, open(a.out + '.json', 'w'), indent=1)
    md = ["# Result of the predefined selection rule", "",
          "The table shows the cross validation (selection phase) measures of each candidate and its acceptability status. "
          "The selection rule was fixed without looking at the data.", "",
          "| Model | Parameters | AUROC | Detection | Latency med. (s) | False alarm in control | Accepted | Tied |", "|---|---|---|---|---|---|---|---|"]
    for x in rows:
        md.append(f"| {x['name']} | {x['params']} | {x['auroc']:.3f} | {x['detect']:.2f} | {x['lat_med']:.1f} | {x['fa_ctrl']:.2f} | "
                  f"{'yes' if x['admissible'] else 'no'} | {'yes' if x.get('tied') else '-'} |")
    md += ["", f"Selected core: {sel['name'] if sel else 'none (no acceptable candidate found)'}"]
    open(a.out + '.md', 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
