"""Physics based sEMG pilot: inverse dynamics + static optimization from fixed kinematics.
Aim: to see whether the required activation amplitude under fatigue (a proxy of sEMG RMS) emerges from the drop in force capacity,
without a hand written coefficient.
Usage: python semg_physics_pilot.py [h5_path] [start_s] [duration_s]

"""
import sys, json, numpy as np, h5py, mujoco
from scipy.signal import savgol_filter
from scipy.linalg import null_space
from scipy.optimize import lsq_linear

H5 = sys.argv[1] if len(sys.argv) > 1 else 'runs/flat30/flat_30min_ref_s0.h5'
T0 = float(sys.argv[2]) if len(sys.argv) > 2 else 120.0
DUR = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
import os
LAMF = float(os.environ.get('LAMF', '1'))      # sensitivity multiplier of the regulation coefficient
OUT = 'results_semg_pilot'
EMG = ['glmax1', 'vaslat', 'recfem', 'bflh', 'gaslat', 'soleus', 'tibant']
LEG_KEYS = ('hip_', 'knee_angle', 'ankle_angle', 'subtalar', 'mtp_')


def config_emg():
    import config
    return list(config.EMG_MUSCLES)


def load():
    m = mujoco.MjModel.from_binary_path('runs/flat30/_model/model.mjb')
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT       # contact is off, GRF is applied by hand
    f = h5py.File(H5, 'r')
    i0, i1 = int(T0 * 100), int((T0 + DUR) * 100)
    q = f['qpos'][i0 - 10:i1 + 10].astype(float)
    strikes = {k: f['strikes/' + k][:] for k in ('t', 'foot')}
    Fm = f['labels/F_muscle'][:]
    return m, q, strikes, Fm


def kinematics(m, q, dt=0.01):
    """qvel and qacc: position differences + Savitzky-Golay smoothing."""
    n = len(q)
    v = np.zeros((n, m.nv))
    for k in range(n - 1):
        mujoco.mj_differentiatePos(m, v[k], dt, q[k], q[k + 1])
    v[-1] = v[-2]
    vs = savgol_filter(v, 15, 3, axis=0)
    a = savgol_filter(vs, 15, 3, deriv=1, delta=dt, axis=0)
    return vs, a


def grf_estimate(m, d, q, qd, wnd=15, dt=0.01):
    """Total GRF from the COM acceleration is split between the feet with the support foot weights, and the COP runs from heel to toe."""
    n = len(q); mass = m.body_subtreemass[1]
    com = np.zeros((n, 3)); foot = np.zeros((n, 2, 2, 3))   # [frame, foot (r,l), (heel,toe), xyz]
    ids = [[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b + s) for b in ('calcn_', 'toes_')] for s in 'rl']
    for k in range(n):
        d.qpos[:] = q[k]; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        com[k] = d.subtree_com[1]
        for s in range(2):
            for j in range(2): foot[k, s, j] = d.xpos[ids[s][j]]
    acc = savgol_filter(com, wnd, 3, deriv=2, delta=dt, axis=0)
    Ftot = mass * (acc - m.opt.gravity)
    h = foot[:, :, :, 2].min(axis=2)                   # foot height
    base = np.percentile(h, 3, axis=0)
    st = (h - base) < 0.025                            # basic support threshold
    st = st & (np.abs(savgol_filter(h, 9, 2, deriv=1, delta=dt, axis=0)) < 0.35)
    w = np.zeros((n, 2))
    for k in range(n):
        if st[k].all():
            dd = np.array([np.linalg.norm(com[k, :2] - foot[k, s].mean(0)[:2]) for s in range(2)])
            w[k] = dd[::-1] / dd.sum()
        elif st[k].any():
            w[k, st[k].argmax()] = 1.0
    Fz = Ftot[:, 2]
    Fz[w.sum(1) == 0] = 0.0                            # flight phase: no GRF
    # support progression: heel-toe COP ratio (percent of the support duration)
    prog = np.zeros((n, 2))
    for s in range(2):
        k = 0
        while k < n:
            if st[k, s]:
                e = k
                while e < n and st[e, s]: e += 1
                prog[k:e, s] = np.linspace(0, 1, e - k)
                k = e
            else: k += 1
    cop = np.zeros((n, 2, 3))
    for s in range(2):
        a = np.clip(1.25 * prog[:, s] - 0.1, 0, 1)[:, None]
        cop[:, s] = foot[:, s, 0] * (1 - a) + foot[:, s, 1] * a
        cop[:, s, 2] = base[s]
    F = np.zeros((n, 2, 3))
    for s in range(2):
        F[:, s] = Ftot * w[:, s:s + 1]
        F[:, s, 2] = np.where(w[:, s] > 0, np.maximum(Ftot[:, 2], 0) * w[:, s], 0)
    return F, cop, st, com, mass, w


def build_sets(m):
    jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
    leg_dofs = [m.jnt_dofadr[j] for j, n in enumerate(jn) if n and n.startswith(LEG_KEYS)]
    leg_dofs = np.array(sorted(leg_dofs))
    # muscle set: only muscles acting on the leg dofs
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    Mo = np.zeros((m.nu, m.nv)); mujoco.mju_sparse2dense(Mo, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
    out = np.setdiff1d(np.arange(m.nv), leg_dofs)
    mus = [i for i in range(m.nu) if np.abs(Mo[i, leg_dofs]).sum() > 0 and np.abs(Mo[i, out]).sum() < 1e-9]
    return leg_dofs, np.array(mus)


def main():
    import os; os.makedirs(OUT, exist_ok=True)
    m, q, strikes, Fm = load()
    d = mujoco.MjData(m)
    qd, qdd = kinematics(m, q)
    F, cop, st, com, mass, W = grf_estimate(m, d, q, qd)
    leg, mus = build_sets(m)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in mus]
    print('leg dof', len(leg), 'muscles', len(mus), 'support ratio', st.mean(0))
    bid = [[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'calcn_' + s)] for s in 'rl']
    n = len(q) - 20
    # levels: uniform fatigue and muscle wise fatigue based on 3CC-r
    levels = {'U0.0': 0.0, 'U0.2': 0.2, 'U0.4': 0.4, 'U0.6': 0.6}
    ml = [(b, s) for s in 'rl' for b in EMG]
    idx_emg = {}
    for i, nm in enumerate(names):
        for b in EMG:
            for s in 'rl':
                if nm == f'{b}_{s}': idx_emg[(b, s)] = i
    # muscle wise fatigue based on 3CC-r: logged muscles use F_m, the others use the mean of the logged leg muscles
    cols = {(b, s): i for i, (b, s) in enumerate([(b, s) for s in 'rl' for b in config_emg()])}
    for tag, row in (('M900', 900), ('M1799', 1799)):
        v = np.full(len(mus), np.nan)
        for (b, s), i in idx_emg.items(): v[i] = Fm[row, cols[(b, s)]]
        v[np.isnan(v)] = np.nanmean(v)
        levels[tag] = v
    A = {k: np.zeros((n, len(mus))) for k in levels}
    res_root = []
    for kk in range(n):
        k = kk + 10
        d.qpos[:] = q[k]; d.qvel[:] = qd[k]; d.qacc[:] = qdd[k]
        mujoco.mj_inverse(m, d)
        tau0 = d.qfrc_inverse.copy()
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        Ftot = tau0[:3].copy()                             # root rows: direct measure of the external force
        wk = W[k]
        Fs = [Ftot * wk[s] if wk.sum() > 0 else np.zeros(3) for s in range(2)]
        if wk.sum() > 0:
            for s in range(2): Fs[s][2] = max(Fs[s][2], 0)
        def root_rows(delta):
            t = np.zeros(6)
            for s in range(2):
                if np.linalg.norm(Fs[s]) == 0: continue
                p = cop[k, s] + np.array([delta[0], delta[1], 0.0])
                jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, None, p, bid[s][0])
                t += jp[:, :6].T @ Fs[s]
            return t
        r0 = root_rows((0, 0)); ex = root_rows((1, 0)) - r0; ey = root_rows((0, 1)) - r0
        if wk.sum() > 0:
            Amat = np.stack([ex[3:], ey[3:]], 1); bvec = tau0[3:6] - r0[3:]
            dl = np.linalg.lstsq(Amat, bvec, rcond=None)[0]
            dl = np.clip(dl, -0.3, 0.3)                    # COP shift is limited (up to 10 cm is reasonable, 30 cm is the upper bound)
        else: dl = np.zeros(2)
        qf_x = np.zeros(m.nv)
        for s in range(2):
            if np.linalg.norm(Fs[s]) == 0: continue
            p = cop[k, s] + np.array([dl[0], dl[1], 0.0])
            jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, None, p, bid[s][0])
            qf_x += jp.T @ Fs[s]
        tau = tau0 - qf_x
        res_root.append(tau[:6].copy())
        # muscle gain and bias: act=0 and act=1
        d.act[:] = 0; mujoco.mj_forward(m, d); f0 = d.actuator_force.copy()
        d.act[:] = 1; mujoco.mj_forward(m, d); f1 = d.actuator_force.copy()
        gain = (f1 - f0)[mus]; bias = f0[mus]
        Mo = np.zeros((m.nu, m.nv)); mujoco.mju_sparse2dense(Mo, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
        mj = Mo[mus][:, leg]                              # muscle -> generalized leg force
        # null space of the equality constraints (knee coupled dofs)
        if mujoco.mj_isSparse(m):
            Jc = np.zeros((d.nefc, m.nv)); mujoco.mju_sparse2dense(Jc, d.efc_J, d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind)
        else:
            Jc = d.efc_J.reshape(d.nefc, m.nv)
        eq = np.nonzero(d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY)[0]
        Jl = Jc[eq][:, leg]; Jl = Jl[np.abs(Jl).sum(1) > 1e-9]
        N = null_space(Jl, rcond=1e-8) if len(Jl) else np.eye(len(leg))
        y0 = N.T @ (tau[leg] - mj.T @ bias)
        for key, lv in levels.items():
            g = gain * (1 - lv)   # lv is a scalar or a per muscle vector
            G = N.T @ (mj.T * g)
            lam = LAMF * 1e-3 * np.linalg.norm(G) ** 2 / G.shape[1]
            Aug = np.vstack([G, np.sqrt(lam) * np.eye(G.shape[1])])
            yy = np.concatenate([y0, np.zeros(G.shape[1])])
            sol = lsq_linear(Aug, yy, bounds=(0, 1), method='bvls')
            A[key][kk] = sol.x
        if kk % 200 == 0: print('frame', kk, '/', n, flush=True)
    np.savez(f'{OUT}/pilot_{int(T0)}' + ('' if LAMF == 1 else f'_lam{LAMF:g}') + '.npz', names=np.array(names), strikes_t=strikes['t'], **{k: v for k, v in A.items()},
             Frgrf=F[10:10 + n], res_root=np.array(res_root), stance=st[10:10 + n], mass=mass)
    print('done')


if __name__ == '__main__':
    main()
