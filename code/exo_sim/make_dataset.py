"""Generates the scenario matrix: for each subject, fatigue on/off x event mode x flat/uphill sessions.
Each session is generated with run_simulation.py, immediately converted to window features, and the raw h5 is deleted (kept with --keep_h5).
Checkpointed: existing npz files are skipped, and an interrupted run continues with the same command.

Usage (pilot, shortened sessions, time compressed fatigue):
  python make_dataset.py --out data/pilot --n_subjects 14 --workers 2 --nproc 16 --flat_min 8 --up_min 5
Full scale (on your own computer):
  python make_dataset.py --out data/full --n_subjects 30 --workers 4 --nproc 12 --flat_min 30 --up_min 10 --real_time_fatigue
"""
import argparse, os, sys, subprocess, shutil, json, time, csv
import numpy as np
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config, features

# (name, scenario, event mode, fatigue)
SCENARIOS = [
    ('flat_fat_default', 'flat', 'default', True),
    ('flat_ctrl_voluntary', 'flat', 'voluntary', False),
    ('flat_ctrl_default', 'flat', 'default', False),
    ('flat_fat_voluntary', 'flat', 'voluntary', True),
    ('uphill_fat_default', 'uphill', 'default', True),
    ('uphill_ctrl_voluntary', 'uphill', 'voluntary', False),
]


def build_manifest(a):
    rows = []
    for s in range(a.start_subject, a.start_subject + a.n_subjects):
        r = np.random.default_rng(30_000 + s)
        for j, (name, kind, ev, fat) in enumerate(SCENARIOS):
            if a.only and name not in a.only.split(','): continue
            minutes = a.flat_min if kind == 'flat' else a.up_min
            ref = 30.0 if kind == 'flat' else 10.0
            if a.real_time_fatigue:
                kmul = 1.0
            else:
                lo, hi = a.kmul_flat if kind == 'flat' else a.kmul_up
                kmul = float(r.uniform(lo, hi))
            if a.single_subject:
                # Single subject: the between day variability of the fatigue rate is kept small (+-kappa_jitter)
                kmul = float(r.uniform(1 - a.kappa_jitter, 1 + a.kappa_jitter)) if a.real_time_fatigue else \
                    float(r.uniform(*(a.kmul_flat if kind == 'flat' else a.kmul_up)))
            kappa = config.KAPPA_DEFAULT * ref / minutes * kmul
            rows.append(dict(subject=s, name=name, kind=kind, events=ev, fatigue=int(fat), minutes=minutes,
                             kappa=round(kappa, 4), seed=1000 * s + j))
    return rows


def run_job(job, a):
    tag = f"S{job['subject']:03d}_{job['name']}"
    out_npz = os.path.join(a.out, 'npz', tag + '.npz')
    if os.path.exists(out_npz):
        return tag, 'skip', 0.0
    t0 = time.time()
    wd = os.path.join(a.out, 'work', tag)
    cmd = [sys.executable, '-u', os.path.join(HERE, 'run_simulation.py'), '--scenario', job['kind'], '--minutes', str(job['minutes']),
           '--grade', str(a.grade), '--seed', str(job['seed']), '--events', job['events'],
           '--kappa', str(job['kappa']), '--effect_scale', str(a.effect_scale), '--outdir', wd]
    if a.single_subject:
        cmd += ['--subject', 'ref']      # single fixed body: 35 years, 1.75 m, 80 kg, fixed effect coefficients
    else:
        cmd += ['--rand_subject', str(job['subject']), '--effect_seed', str(job['subject'])]
    if not job['fatigue']:
        cmd.append('--fatigue_off')
    if a.exclude_family: cmd += ['--exclude_family', a.exclude_family]
    if True: cmd += ['--rec_mul', str(a.rec_mul)]
    env = dict(os.environ, EXO_NPROC=str(a.nproc))
    with open(os.path.join(a.out, 'logs', tag + '.log'), 'w') as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
    h5s = [f for f in os.listdir(wd) if f.endswith('.h5')] if os.path.isdir(wd) else []
    if rc != 0 or not h5s:
        return tag, f'ERROR rc={rc}', time.time() - t0
    nw, onset = features.extract(os.path.join(wd, h5s[0]), out_npz + '.tmp.npz')
    os.replace(out_npz + '.tmp.npz', out_npz)
    if not a.keep_h5:
        shutil.rmtree(wd, ignore_errors=True)
    return tag, f'ok nw={nw} onset={onset:.0f}s', time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/pilot')
    ap.add_argument('--n_subjects', type=int, default=14)
    ap.add_argument('--start_subject', type=int, default=0)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--nproc', type=int, default=16)
    ap.add_argument('--flat_min', type=float, default=8)
    ap.add_argument('--up_min', type=float, default=5)
    ap.add_argument('--grade', type=float, default=0.07)
    ap.add_argument('--real_time_fatigue', action='store_true', help='no fatigue time compression (full scale)')
    ap.add_argument('--single_subject', action='store_true', help='single fixed body (ref), each "subject" becomes an independent trial (seed)')
    ap.add_argument('--kappa_jitter', type=float, default=0.10, help='real time fatigue rate variability within a single subject (proportional)')
    ap.add_argument('--effect_scale', type=float, default=1.0, help='multiplier of the fatigue effect coefficients (stress set)')
    ap.add_argument('--kmul_flat', type=float, nargs=2, default=[0.4, 1.8], help='flat kappa multiplier range (v5: wide, includes high fatigue)')
    ap.add_argument('--kmul_up', type=float, nargs=2, default=[0.9, 1.8], help='uphill kappa multiplier range')
    ap.add_argument('--only', default='', help='comma separated scenario names (empty: all)')
    ap.add_argument('--exclude_family', default='', help='effect family exclusion test')
    ap.add_argument('--rec_mul', type=float, default=0.6)
    ap.add_argument('--keep_h5', action='store_true')
    a = ap.parse_args()
    for d in ('npz', 'logs', 'work'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    jobs = build_manifest(a)
    with open(os.path.join(a.out, 'manifest.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(jobs[0].keys())); w.writeheader(); w.writerows(jobs)
    print(f'{len(jobs)} sessions, {a.workers} work chunks x {a.nproc} processes', flush=True)
    t0 = time.time(); done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for tag, st, dt in ex.map(lambda j: run_job(j, a), jobs):
            done += 1
            print(f'[{done}/{len(jobs)}] {tag} {st} {dt:.0f}s (total {time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
