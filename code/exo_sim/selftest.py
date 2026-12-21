"""Self test: produces a short run and checks the QC thresholds and physical consistency.
Usage:  python selftest.py            (about a 1 min flat run + a 1 min uphill run)

"""
import config
import subprocess, sys, json, os, glob
import numpy as np
import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'runs', 'selftest')


def run(scen, grade):
    cmd = [sys.executable, '-u', os.path.join(HERE, 'run_simulation.py'), '--scenario', scen, '--minutes', '1',
           '--grade', str(grade), '--events', 'none', '--outdir', os.path.join(OUT, scen)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return glob.glob(os.path.join(OUT, scen, '*.h5'))[0]


def check(name, ok, val):
    print(f'[{"OK " if ok else "FAIL"}] {name}: {val}')
    return ok


def main():
    allok = True
    for scen, grade in (('flat', 0.0), ('uphill', 0.07)):
        p = run(scen, grade)
        with h5py.File(p, 'r') as h:
            qc = json.loads(h.attrs['qc'])
            acc = h['imu/acc_clean'][:]
            names = json.loads(h['metrics'].attrs['names'])
            M = h['metrics/data'][:]
            q = h['qpos'][:]
        print('---', scen, grade)
        allok &= check('IK position error mean (mm) < 3', qc['ik_pos_err_mm_mean'] < 3, round(qc['ik_pos_err_mm_mean'], 2))
        allok &= check('IK position error p99 (mm) < 20', qc['ik_pos_err_mm_p99'] < 20, round(qc['ik_pos_err_mm_p99'], 2))
        allok &= check('IK rotation error p99 (deg) < 10', qc['ik_rot_err_deg_p99'] < 10, round(qc['ik_rot_err_deg_p99'], 2))
        allok &= check('unreachable frame ratio == 0', qc['unreachable_frac'] == 0, qc['unreachable_frac'])
        allok &= check('chunk junction jump < 3 x median', qc['join_jump_max_over_median'] < 3, round(qc['join_jump_max_over_median'], 2))
        lo, hi = (0.9, 1.4) if scen == 'flat' else (0.6, 1.1)
        allok &= check('mean speed plausible', lo < qc['mean_speed_mps'] < hi, round(qc['mean_speed_mps'], 3))
        allok &= check('acceleration norm median ~ g (8.5-11.5)', 8.5 < qc['acc_norm_median'] < 11.5, round(qc['acc_norm_median'], 2))
        allok &= check('qpos finite', bool(np.isfinite(q).all()), 'ok')
        allok &= check('IMU finite', bool(np.isfinite(acc).all()), 'ok')
        j = names.index('torso_pitch_g') if 'torso_pitch_g' in names else None
        if j is not None:
            allok &= check('trunk tilt in a plausible range (-10, 30 deg)', -10 < M[:, j].mean() < 30, round(float(M[:, j].mean()), 2))
    print('RESULT:', 'ALL CHECKS PASSED' if allok else 'SOME CHECKS FAILED')
    sys.exit(0 if allok else 1)


if __name__ == '__main__':
    main()
