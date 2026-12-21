"""Training with subject wise cross validation. Session predictions are saved for each test subject.

Usage example:
  python train.py --data data/pilot/npz --model GraphMamba --norm calib --modality both --folds 5 --epochs 40 --out results/GraphMamba_calib
Output: <out>/preds/<session>.npz (test predictions), <out>/log.json (loss curves), <out>/fold*.pt (weights)
Note: the number of epochs is fixed, and no tuning is done on the test set. Time is not given as an input.

"""
import argparse
import gc
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as Fn

from data import load_sessions, Normalizer, Item, collate, to_nodes, node_index, modality_mask
from models import build, n_params


def make_folds(subjects, k):
    subjects = sorted(set(subjects))
    return [subjects[i::k] for i in range(k)]


def masked_mean(v, m):
    return (v * m).sum() / (m.sum() + 1e-6)


def compute_loss(out, b, cw, w):
    v = b['valid']
    l_fat = masked_mean(Fn.binary_cross_entropy_with_logits(out['fat'], b['fat'], reduction='none'), v)
    l_F = masked_mean(Fn.smooth_l1_loss(out['F'], b['F'], reduction='none', beta=0.1), v)
    l_Ff = masked_mean(Fn.smooth_l1_loss(out['Ff'], b['Ff'], reduction='none', beta=0.1), v * b['fm'])
    ce = Fn.cross_entropy(out['cause'].transpose(1, 2), b['cause'], weight=cw, reduction='none')
    l_c = masked_mean(ce, v)
    pm = b['pmask'] * v[..., None, None]
    l_p = masked_mean(Fn.smooth_l1_loss(out['pose'], b['pose'], reduction='none'), pm)
    tot = w['fat'] * l_fat + w['F'] * l_F + w['Ff'] * l_Ff + w['cause'] * l_c + w['pose'] * l_p
    return tot, dict(fat=l_fat.item(), F=l_F.item(), Ff=l_Ff.item(), cause=l_c.item(), pose=l_p.item())


def forward(model, x, idx, mmask):
    inp = to_nodes(x, idx, mmask) if model.uses_nodes else x * mmask
    out, _ = model(inp)
    return out


def run_fold(args, fold_id, test_subj, sessions, out_dir, idx, mmask):
    tr = [s for s in sessions if s.subject not in test_subj]
    if args.train_exclude:                          # unseen cause test: leave certain scenarios out of training
        tr = [s for s in tr if args.train_exclude not in s.scenario]
    te = [s for s in sessions if s.subject in test_subj]
    norm = Normalizer(args.norm).fit(tr)
    tr_items = [Item(s, norm) for s in tr]
    te_items = [Item(s, norm) for s in te]
    torch.manual_seed(args.seed + fold_id)
    rng = np.random.default_rng(args.seed + fold_id)
    model = build(args.model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * int(np.ceil(len(tr_items) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    cnt = np.bincount(np.concatenate([s.cause for s in tr]), minlength=3).astype(np.float64) + 1
    cw = torch.tensor((cnt.sum() / cnt) ** 0.5, dtype=torch.float32)
    cw = cw / cw.mean()
    w = dict(fat=1.0, F=2.0, Ff=1.0, cause=0.5, pose=args.pose_w)
    hist = []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(len(tr_items))
        agg, n = {}, 0
        for i in range(0, len(perm), args.bs):
            b = collate([tr_items[j] for j in perm[i:i + args.bs]], crop=40, rng=rng, noise=args.noise, drop=args.fdrop)
            out = forward(model, b['x'], idx, mmask)
            loss, parts = compute_loss(out, b, cw, w)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0) + v
            n += 1
        parts = {k: v / n for k, v in agg.items()}
        parts['epoch'] = ep
        hist.append(parts)
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"[fold {fold_id}] ep {ep:3d} " + ' '.join(f"{k}={v:.3f}" for k, v in parts.items() if k != 'epoch')
                  + f" ({time.time() - t0:.0f}s)", flush=True)
    torch.save(model.state_dict(), os.path.join(out_dir, f'fold{fold_id}.pt'))
    # test predictions (per session, B=1, causal)
    model.eval()
    os.makedirs(os.path.join(out_dir, 'preds'), exist_ok=True)
    with torch.no_grad():
        for it in te_items:
            b = collate([it])
            o = forward(model, b['x'], idx, mmask)
            s = it.s
            np.savez_compressed(os.path.join(out_dir, 'preds', s.name + '.npz'),
                                p_fat=torch.sigmoid(o['fat'])[0].numpy(), F_hat=o['F'][0].numpy(),
                                Ff_hat=o['Ff'][0].numpy(), cause_prob=o['cause'].softmax(-1)[0].numpy(),
                                pose_hat=o['pose'][0].numpy(), pose_true=it.pose.numpy(), pmask=s.pmask,
                                F=s.F, F_fore=s.F_fore, fore_mask=s.fore_mask, fat_state=s.fat_state, cause=s.cause,
                                evtype=s.evtype, t_end=s.t_end, pmu=norm.pmu, psd=norm.psd, onset_t=s.onset_t, fatigue_off=int(s.fatigue_off),
                                scenario=s.scenario, subject=s.subject)
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/pilot/npz')
    ap.add_argument('--model', default='GraphMamba')
    ap.add_argument('--norm', default='calib', choices=['pop', 'calib'])
    ap.add_argument('--modality', default='both', choices=['both', 'imu', 'emg'])
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--only_fold', type=int, default=-1)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--noise', type=float, default=0.05)
    ap.add_argument('--fdrop', type=float, default=0.05)
    ap.add_argument('--pose_w', type=float, default=0.3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--train_exclude', default='', help="scenario substring to leave out of training (e.g. voluntary)")
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    sessions = load_sessions(args.data)
    folds = make_folds([s.subject for s in sessions], args.folds)
    idx = torch.from_numpy(node_index())
    mmask = torch.from_numpy(modality_mask(args.modality))
    m = build(args.model)
    print(f"model={args.model} param={n_params(m)} session={len(sessions)} subject={sum(len(f) for f in folds)} "
          f"norm={args.norm} modality={args.modality}", flush=True)
    log = dict(args=vars(args), params=n_params(m), folds={})
    for k, ts in enumerate(folds):
        if args.only_fold >= 0 and k != args.only_fold:
            continue
        hp = os.path.join(args.out, f'hist{k}.json')
        if os.path.exists(hp):                      # fold was completed earlier (restart support)
            log['folds'][k] = dict(test_subjects=ts, hist=json.load(open(hp)))
            print(f'[fold {k}] already completed, skipped', flush=True)
            continue
        hist = run_fold(args, k, ts, sessions, args.out, idx, mmask)
        json.dump(hist, open(hp, 'w'))
        log['folds'][k] = dict(test_subjects=ts, hist=hist)
        json.dump(log, open(os.path.join(args.out, 'log.json'), 'w'))
        gc.collect()
    print('done', flush=True)


if __name__ == '__main__':
    main()
