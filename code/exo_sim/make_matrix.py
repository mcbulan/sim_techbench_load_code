"""Session generation for the v5 experiment matrix and the effect family exclusion test.
Experiments (each 8 min flat walking, default events, each subject has a different random body and effect sample):
  matrix:    A_none (no fatigue), B_low (kmul 0.4), C_mid (0.7), D_high (1.0), D2_veryhigh (1.4), E_rest (D + 5 min real rest, at minute 4)
  exclusion: in the D_high condition, same subject and same effect sample, one effect family (or group) is neutralized, or all coefficients x0.5 / x1.5
The F condition (sensor corruption) does not need a separate simulation, it is applied to the D_high data with robustness.py.
Output: data/v5_matrix/<condition>/npz/S###_<condition>.npz
"""
import argparse, os, sys, subprocess, shutil, time, csv
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import config, features

MIN = 8.0
KREF = config.KAPPA_DEFAULT * 30.0 / MIN
MATRIX = {
    'A_none': dict(kmul=1.0, extra=['--fatigue_off']),
    'B_low': dict(kmul=0.4, extra=[]),
    'C_mid': dict(kmul=0.7, extra=[]),
    'D_high': dict(kmul=1.0, extra=[]),
    'D2_veryhigh': dict(kmul=1.4, extra=[]),
    'E_rest': dict(kmul=1.0, extra=['--rest_at', '240', '--rest_phys_min', '5']),
}
EXCL = {f'X_{k}': dict(kmul=1.0, extra=['--exclude_family', k]) for k in
        ('spatiotemporal', 'variability', 'trunk', 'arm', 'lower_limb', 'emg_spectral', 'emg_amplitude', 'all_emg', 'all_kin')}
EXCL['X_scale05'] = dict(kmul=1.0, extra=['--effect_scale', '0.5'])
EXCL['X_scale15'] = dict(kmul=1.0, extra=['--effect_scale', '1.5'])
# Gate 2: effect size, fatigue rate, and confounding event level axes (gate2 set)
GATE2 = {k: MATRIX[k] for k in ('A_none', 'B_low', 'C_mid', 'D_high', 'D2_veryhigh')}
GATE2['X_scale025'] = dict(kmul=1.0, extra=['--effect_scale', '0.25'])
GATE2['X_scale05'] = EXCL['X_scale05']; GATE2['X_scale15'] = EXCL['X_scale15']
for ev in ('none', 'voluntary'):  # Note: CPU quota is 2 cores, 'transient' was left to a separate run
    GATE2[f'G_ev_{ev}'] = dict(kmul=1.0, extra=['--events', ev])
    GATE2[f'C_ev_{ev}'] = dict(kmul=1.0, extra=['--events', ev, '--fatigue_off'])

def run_job(subj, cond, spec, a):
    tag = f'S{subj:03d}_{cond}'
    od = os.path.join(a.out, cond); os.makedirs(os.path.join(od, 'npz'), exist_ok=True); os.makedirs(os.path.join(a.out, 'logs'), exist_ok=True)
    npz = os.path.join(od, 'npz', tag + '.npz')
    if os.path.exists(npz): return tag, 'skip'
    wd = os.path.join(a.out, 'work', tag)
    cmd = [sys.executable, '-u', os.path.join(HERE, 'run_simulation.py'), '--scenario', 'flat', '--minutes', str(MIN), '--seed', str(1000 * subj + 7),
           '--events', 'default', '--kappa', str(round(KREF * spec['kmul'], 4)), '--rand_subject', str(subj), '--effect_seed', str(subj), '--outdir', wd] + spec['extra']
    env = dict(os.environ, EXO_NPROC=str(a.nproc))
    with open(os.path.join(a.out, 'logs', tag + '.log'), 'w') as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
    h5s = [f for f in os.listdir(wd) if f.endswith('.h5')] if os.path.isdir(wd) else []
    if rc != 0 or not h5s: return tag, f'ERROR rc={rc}'
    nw, onset = features.extract(os.path.join(wd, h5s[0]), npz + '.tmp.npz'); os.replace(npz + '.tmp.npz', npz)
    shutil.rmtree(wd, ignore_errors=True)
    return tag, f'ok nw={nw} onset={onset:.0f}'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/v5_matrix'); ap.add_argument('--set', default='matrix', choices=['matrix', 'excl', 'gate2'])
    ap.add_argument('--start_subject', type=int, default=100); ap.add_argument('--n_subjects', type=int, default=8)
    ap.add_argument('--workers', type=int, default=3); ap.add_argument('--nproc', type=int, default=16)
    ap.add_argument('--wait_pid', type=int, default=None)
    a = ap.parse_args()
    if a.wait_pid:
        while os.path.exists(f'/proc/{a.wait_pid}'): time.sleep(20)
    conds = {'matrix': MATRIX, 'excl': EXCL, 'gate2': GATE2}[a.set]
    jobs = [(s, c, sp) for c, sp in conds.items() for s in range(a.start_subject, a.start_subject + a.n_subjects)]
    print(len(jobs), 'sessions', flush=True); t0 = time.time(); n = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for tag, st in ex.map(lambda j: run_job(j[0], j[1], j[2], a), jobs):
            n += 1; print(f'[{n}/{len(jobs)}] {tag} {st} ({time.time() - t0:.0f}s)', flush=True)

if __name__ == '__main__':
    main()
