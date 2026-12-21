"""Main run script: long walking (flat / uphill) simulation, with a synthetic IMU + sEMG + trunk tilt log.
Usage examples:
  python run_simulation.py --scenario flat   --minutes 30 --outdir runs/flat30
  python run_simulation.py --scenario uphill --minutes 10 --grade 0.07 --outdir runs/uphill10
  python run_simulation.py --protocol --outdir runs/protocol      (5 runs: flat30, uphill10, flat30, uphill10, flat30)

"""
import config
import argparse, os, json, time, sys
import numpy as np
import multiprocessing as mp

import model_builder, fatigue_model, gait, sensors
from kinematics import Kin, ORIGIN

CH = 6000      # work chunk (frames)
MARG = 100     # margin for the IMU derivative (frames)
_PLAN = None
_W = {}

def _init(mjb, grade, imu_names):
    import mujoco
    kin = Kin(mjb, grade)
    ids = [mujoco.mj_name2id(kin.m, mujoco.mjtObj.mjOBJ_SITE, f'site_{n}_imu') for n in imu_names]
    _W['kin'] = kin; _W['ids'] = np.array(ids)

def _frame(kin, p, i):
    return dict(P=kin.frame_world(p['s_p'][i], p['y_p'][i], p['h_p'][i]), psi=p['psi'][i], rho=p['rho'][i], tau=p['tau'][i],
                t_head=p['t_head'][i], t_lat=p['t_lat'][i], t_pitch=p['t_pitch'][i],
                phi_r=p['phi_r'][i], phi_l=p['phi_l'][i], elbow_r=p['elbow_r'][i], elbow_l=p['elbow_l'][i],
                pos_r=kin.frame_world(p['sR'][i], p['yR'][i], p['hR'][i]), alpha_r=p['aR'][i],
                pos_l=kin.frame_world(p['sL'][i], p['yL'][i], p['hL'][i]), alpha_l=p['aL'][i], drop=p['drop'][i])

def _work(job):
    a, b, n = job                      # core [a,b), total n frames
    kin = _W['kin']; ids = _W['ids']; p = _PLAN
    lo, hi = max(0, a - MARG), min(n, b + MARG)
    m = hi - lo
    q = np.zeros((m, kin.m.nq), np.float32); M = np.zeros((m, len(kin.METRICS)), np.float32)
    pos = np.zeros((m, len(ids), 3)); R = np.zeros((m, len(ids), 3, 3))
    kin.reset()
    for k, i in enumerate(range(lo, hi)):
        ep, er = kin.solve(_frame(kin, p, i), 40 if k == 0 else 5)
        M[k] = kin.metrics(ep, er); q[k] = kin.d.qpos
        pos[k] = kin.d.site_xpos[ids]; R[k] = kin.d.site_xmat[ids].reshape(-1, 3, 3)
    acc, gyr = sensors.imu_from_kinematics(pos, R)
    sl = slice(a - lo, a - lo + (b - a))
    return a, q[sl], M[sl], acc[sl], gyr[sl]

def stride_table(plan, M, names):
    """Per step summary table (for CSV). M: (n,22) metrics at 100 Hz."""
    st = plan['strikes']; t = plan['t']; T = t[-1]
    ix = {n: j for j, n in enumerate(names)}
    rows = []
    for k in range(1, len(st['t']) - 2):
        t0, t1 = st['t'][k], st['t'][k + 2]
        if t0 < 0 or t1 > T: continue
        sl = slice(int(round(t0 * config.FS)), int(round(t1 * config.FS)) + 1)
        sw = 0.5 * (M[sl, ix['arm_swing_r']] + M[sl, ix['arm_swing_l']])
        swr = M[sl, ix['arm_swing_r']]; swl = M[sl, ix['arm_swing_l']]
        rows.append([t0, st['len'][k], st['dt'][k], 60.0 / st['dt'][k],
                     0.5 * (swr.max() - swr.min()) / 2 + 0.5 * (swl.max() - swl.min()) / 2,
                     M[sl, ix['torso_pitch_g']].mean(), M[sl, ix['torso_pitch_slope']].mean(),
                     0.5 * (M[sl, ix['torso_lat_left']].max() - M[sl, ix['torso_lat_left']].min()),
                     M[sl, ix['shoulder_h_rel']].mean(), M[sl, ix['shoulder_roll']].mean(),
                     plan['F'][sl].mean(), int(np.bincount(plan['fatigue_class'][sl]).argmax()),
                     int(np.bincount(plan['event_class'][sl]).argmax())])
    hdr = ['t_s', 'step_len_m', 'step_time_s', 'cadence_spm', 'arm_swing_amp_deg', 'torso_pitch_g_deg', 'torso_pitch_slope_deg',
           'torso_lat_range_deg', 'shoulder_h_rel_m', 'shoulder_roll_deg', 'F', 'fatigue_class', 'event_class']
    return hdr, np.array(rows)

def run_one(a, outdir, scen_kind, minutes, seed, label=''):
    import h5py
    t_start = time.time()
    subj = config.random_subject(a.rand_subject) if a.rand_subject is not None else config.PROFILES[a.subject]
    import effects
    excl = [x for x in (a.exclude_family or '').split(',') if x]
    if a.effect_seed is not None:
        eff = effects.sample_effects(a.effect_seed, excl, a.effect_scale)      # sourced range, sign sampling
        sensors.NOISE_SCALE = eff['imu_noise_scale']
    else:
        effects.set_nominal(excl, a.effect_scale)                                   # single subject nominal values
        eff = dict(effects.nominal(), excluded=sorted(effects.expand(excl)), scale=a.effect_scale)
    if a.height or a.mass:
        import dataclasses
        subj = dataclasses.replace(subj, height=a.height or subj.height, mass=a.mass or subj.mass, name=subj.name)
    scen = config.make_scenario(scen_kind, minutes, a.grade)
    T = scen.minutes * 60.0
    os.makedirs(outdir, exist_ok=True)
    mjb, meta = model_builder.build(os.path.join(outdir, '_model'), subj.mass, scen.grade, subj.name, beads=True)
    events = gait.make_events(T, a.events, seed)
    kappa = a.kappa
    if a.fatigue_off:
        kappa = 1e-4
    elif a.auto_kappa:
        ref = 30.0 if scen_kind == 'flat' else 10.0
        kappa = config.KAPPA_DEFAULT * ref / scen.minutes
    rest = None
    if a.rest_at is not None:
        kap = kappa if kappa is not None else config.KAPPA_DEFAULT
        rest = (float(a.rest_at), 60.0 * a.rest_phys_min * config.KAPPA_DEFAULT / kap)   # real minutes -> simulation seconds (consistent with the kappa compression)
    F_t, F_g, F_m, F_full = fatigue_model.compute_fatigue(mjb, scen, subj, T, gait.act_mul_fn(events), kappa, seed,
                                                          rec_mul=a.rec_mul, rest=rest, full=True)
    plan = gait.build_plan(scen, subj, T, F_t, F_g, events, seed, F_m=F_m)
    n = len(plan['t'])
    print(f'[{label}] {scen.name} {scen.minutes} dk, {n} frames, F_final={F_g[-1]:.3f}, event={[e["type"] for e in events]}', flush=True)
    global _PLAN
    _PLAN = plan
    imu_names = [s['name'] for s in meta['imu']]
    jobs = [(i, min(i + CH, n), n) for i in range(0, n, CH)]
    nproc = max(1, min(int(os.environ.get("EXO_NPROC", "16")), len(jobs)))
    ctx = mp.get_context('fork')
    with ctx.Pool(nproc, initializer=_init, initargs=(mjb, scen.grade, imu_names)) as pool:
        res = pool.map(_work, jobs, chunksize=1)
    res.sort(key=lambda r: r[0])
    q = np.concatenate([r[1] for r in res]); M = np.concatenate([r[2] for r in res])
    acc_c = np.concatenate([r[3] for r in res]); gyr_c = np.concatenate([r[4] for r in res])
    # root position: progress along the slope axis is removed (small numbers)
    dv = np.array([0, -np.cos(scen.theta), np.sin(scen.theta)])
    q[:, :3] = (q[:, :3].astype(np.float64) - (ORIGIN[None] + plan['s_p'][:, None] * dv[None])).astype(np.float32)
    acc, gyr = sensors.add_imu_noise(acc_c, gyr_c, seed)
    emg = sensors.emg_stage(plan, scen, subj, F_t, F_m, seed, a.save_raw_emg)
    # ---- QC
    jn = [np.linalg.norm(q[b, 7:] - q[b - 1, 7:]) for (_, b, _) in jobs[:-1]]
    med = np.median(np.linalg.norm(np.diff(q[:, 7:], axis=0), axis=1))
    mnames = list(__import__('kinematics').Kin.METRICS)
    ixm = {k: j for j, k in enumerate(mnames)}
    qc = dict(ik_pos_err_mm_mean=float(M[:, ixm['ik_pos_err_r_mm']].mean() / 2 + M[:, ixm['ik_pos_err_l_mm']].mean() / 2),
              ik_pos_err_mm_p99=float(np.percentile(np.maximum(M[:, ixm['ik_pos_err_r_mm']], M[:, ixm['ik_pos_err_l_mm']]), 99)),
              ik_rot_err_deg_p99=float(np.percentile(M[:, ixm['ik_rot_err_deg']], 99)),
              unreachable_frac=float(plan['unreachable'].mean()),
              join_jump_max_over_median=float(max(jn) / med) if jn else 0.0,
              mean_speed_mps=float(plan['speed'].mean()), n_frames=int(n), n_strikes=int(len(plan['strikes']['t'])),
              acc_norm_median=float(np.median(np.linalg.norm(acc_c, axis=2))), wall_s=float(time.time() - t_start))
    print('QC', json.dumps(qc), flush=True)
    # ---- write
    base = f'{scen.name}_{int(round(scen.minutes))}min_{subj.name}_s{seed}'
    h5p = os.path.join(outdir, base + '.h5')
    with h5py.File(h5p, 'w') as h:
        h.create_dataset('time', data=plan['t'])
        h.create_dataset('qpos', data=q, compression='gzip', compression_opts=4)
        g = h.create_group('metrics'); g.create_dataset('data', data=M); g.attrs['names'] = json.dumps(mnames)
        g = h.create_group('imu')
        for k, v in (('acc_clean', acc_c), ('gyro_clean', gyr_c), ('acc', acc), ('gyro', gyr)):
            g.create_dataset(k, data=v, compression='gzip', compression_opts=4)
        g.attrs['names'] = json.dumps(imu_names); g.attrs['fs'] = config.FS
        g = h.create_group('emg'); g.create_dataset('feat', data=emg['feat']); g.create_dataset('t', data=emg['t'])
        g.attrs['names'] = json.dumps(emg['names']); g.attrs['feature_names'] = json.dumps(['RMS', 'MDF_Hz', 'MNF_Hz'])
        g.attrs['fs_raw'] = config.FS_EMG; g.attrs['win_s'] = 0.25
        if emg['raw'] is not None: g.create_dataset('raw', data=emg['raw'], compression='gzip', compression_opts=4)
        g = h.create_group('labels')
        for k in ('F', 'fatigue_class', 'event_class', 'event_type'): g.create_dataset(k, data=plan[k])
        g.create_dataset('F_muscle', data=F_m); g.create_dataset('F_muscle_t', data=F_t)
        g.attrs['event_id'] = json.dumps(gait.EVENT_ID)
        g.attrs['class_info'] = 'fatigue_class: 0 fresh (F<0.2), 1 moderate (0.2-0.5), 2 fatigued (>=0.5). event_class: 0 none, 1 transient, 2 persistent'
        g = h.create_group('plan')
        for k in ('s_p', 'y_p', 'h_p', 'speed', 'lean_cmd_deg', 'arm_amp_cmd', 'drop', 'PhiR', 'PhiL'):
            g.create_dataset(k, data=plan[k].astype(np.float64 if k == 's_p' else np.float32))
        g = h.create_group('strikes')
        for k, v in plan['strikes'].items(): g.create_dataset(k, data=v)
        h.attrs['grade'] = scen.grade; h.attrs['scenario'] = scen.name; h.attrs['subject'] = json.dumps(dict(name=subj.name, age=subj.age, height=subj.height, mass=subj.mass, sex=subj.sex, speed_mul=subj.speed_mul, arm_mul=subj.arm_mul, fat_mul=subj.fat_mul))
        h.attrs['kappa'] = kappa if kappa is not None else config.KAPPA_DEFAULT
        h.attrs['fatigue_off'] = int(a.fatigue_off); h.attrs['effects'] = json.dumps(eff); h.attrs['events_mode'] = a.events
        h.attrs['events'] = json.dumps(events); h.attrs['rest'] = json.dumps(rest); h.attrs['F_full'] = json.dumps([round(float(x), 4) for x in F_full[::5]]); h.attrs['rec_mul'] = a.rec_mul; h.attrs['qc'] = json.dumps(qc)
        h.attrs['model_mjb'] = '_model/model.mjb'; h.attrs['origin'] = ORIGIN
        h.attrs['seed'] = seed
        h.attrs['note'] = 'Simulation only. Kinematics driven digital twin, template sEMG, assigned fatigue effects (config.FATIGUE).'
    # 10 Hz log
    import csv
    step = 10
    cols = mnames + ['speed_mps', 'F', 'fatigue_class', 'event_class']
    X = np.column_stack([M, plan['speed'], plan['F'], plan['fatigue_class'], plan['event_class']])[::step]
    with open(os.path.join(outdir, base + '_log10hz.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['t_s'] + cols)
        for t_, r in zip(plan['t'][::step], X): w.writerow([f'{t_:.2f}'] + [f'{x:.4f}' for x in r])
    hdr, rows = stride_table(plan, M, mnames)
    with open(os.path.join(outdir, base + '_strides.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(hdr)
        for r in rows: w.writerow([f'{x:.4f}' for x in r])
    json.dump(qc, open(os.path.join(outdir, base + '_qc.json'), 'w'), indent=1)
    print('written:', h5p, f'({time.time() - t_start:.0f} s)', flush=True)
    return h5p, qc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenario', default='flat', choices=['flat', 'uphill'])
    ap.add_argument('--minutes', type=float, default=None)
    ap.add_argument('--grade', type=float, default=0.07)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--events', default='default', choices=['none', 'transient', 'default', 'voluntary'])
    ap.add_argument('--subject', default='ref', choices=list(config.PROFILES))
    ap.add_argument('--height', type=float, default=None); ap.add_argument('--mass', type=float, default=None)
    ap.add_argument('--kappa', type=float, default=None)
    ap.add_argument('--rand_subject', type=int, default=None, help='random subject seed')
    ap.add_argument('--effect_seed', type=int, default=None, help='randomization of fatigue effect magnitudes and the IMU noise scale')
    ap.add_argument('--effect_scale', type=float, default=1.0, help='multiplier of the fatigue effect coefficients (stress test, default 1)')
    ap.add_argument('--fatigue_off', action='store_true', help='control: no fatigue (F~0)')
    ap.add_argument('--auto_kappa', action='store_true', help='advance fatigue time compressed in a shortened session')
    ap.add_argument('--exclude_family', default='', help='comma separated effect family / group (example: trunk,all_emg)')
    ap.add_argument('--rec_mul', type=float, default=0.6, help='3CC-r recovery r multiplier')
    ap.add_argument('--rest_at', type=float, default=None, help='rest start (walking time, simulation s)')
    ap.add_argument('--rest_phys_min', type=float, default=5.0, help='rest duration (real min, becomes simulation s according to the kappa compression)')
    ap.add_argument('--save_raw_emg', action='store_true')
    ap.add_argument('--outdir', default='runs/demo')
    ap.add_argument('--protocol', action='store_true', help='5 runs: flat30, uphill10, flat30, uphill10, flat30')
    a = ap.parse_args()
    if a.protocol:
        seq = [('flat', 30), ('uphill', 10), ('flat', 30), ('uphill', 10), ('flat', 30)]
        for i, (k, mi) in enumerate(seq):
            run_one(a, os.path.join(a.outdir, f'trial{i + 1}_{k}'), k, a.minutes or mi, a.seed + i, f'trial{i + 1}')
    else:
        run_one(a, a.outdir, a.scenario, a.minutes, a.seed, 'run')

if __name__ == '__main__':
    main()
