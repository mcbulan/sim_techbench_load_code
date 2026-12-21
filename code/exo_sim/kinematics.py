"""Kinematic solver: gait plan -> MyoFullBody qpos (root, trunk, arm, leg IK) and trunk lean metrics.
The model is not driven dynamically, it is moved kinematically as a 'digital twin'."""
import config  # thread env
import numpy as np, mujoco
from myo_sim.physics.joint_coupling import JointCouplings, project_joint_couplings

S_REF = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)
ORIGIN = np.array([-0.025, 0.214, 0.0])
D2R = np.pi / 180

def Rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def Ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def Rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def rot_err(Rc, Rt):
    return 0.5 * sum(np.cross(Rc[:, i], Rt[:, i]) for i in range(3))

LEG_J = ['hip_flexion', 'hip_adduction', 'hip_rotation', 'knee_angle', 'ankle_angle', 'subtalar_angle']
ARM_J = ['elv_angle', 'shoulder_elv']

class Kin:
    def __init__(self, mjb, grade):
        self.m = mujoco.MjModel.from_binary_path(mjb); m = self.m
        self.d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, self.d, 0); mujoco.mj_forward(m, self.d)
        self.q0 = self.d.qpos.copy()
        self.th = float(np.arctan(grade))
        th = self.th
        self.dv = np.array([0, -np.cos(th), np.sin(th)])
        self.nv_ = np.array([0, np.sin(th), np.cos(th)])
        self.ev = np.array([1.0, 0, 0])
        self.B = np.column_stack([self.dv, self.nv_, -self.ev])
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.bid = bid
        self.b = {n: bid(n) for n in ['pelvis', 'torso', 'head', 'humerus_r', 'humerus_l', 'ulna_r', 'ulna_l',
                                       'calcn_r', 'calcn_l', 'femur_r', 'femur_l', 'Full Body']}
        self.X0 = {n: self.d.xmat[self.b[n]].reshape(3, 3).copy() for n in self.b}
        pel0 = self.d.xpos[self.b['pelvis']].copy()
        self.off0 = pel0 - self.q0[:3]
        self.Rroot0 = self.d.xmat[self.b['Full Body']].reshape(3, 3).copy()
        self.dof = {}; self.qadr = {}
        for side in ('r', 'l'):
            self.dof[('leg', side)] = [m.jnt_dofadr[jid(f'{j}_{side}')] for j in LEG_J]
            self.qadr[('leg', side)] = [m.jnt_qposadr[jid(f'{j}_{side}')] for j in LEG_J]
            self.dof[('arm', side)] = [m.jnt_dofadr[jid(f'{j}_{side}')] for j in ARM_J]
            self.qadr[('arm', side)] = [m.jnt_qposadr[jid(f'{j}_{side}')] for j in ARM_J]
            self.qadr[('elbow', side)] = m.jnt_qposadr[jid(f'elbow_flexion_{side}')]
            self.qadr[('drop', side)] = m.jnt_qposadr[jid(f'sternoclavicular_r3_{side}')]
        self.trunk_q = [m.jnt_qposadr[jid(n)] for n in ('flex_extension', 'lat_bending', 'axial_rotation')]
        self.trunk_dof = [m.jnt_dofadr[jid(n)] for n in ('flex_extension', 'lat_bending', 'axial_rotation')]
        self.cp = JointCouplings.from_model(m)
        self.jr = m.jnt_range
        self.jidx = {}  # qposadr -> joint range
        self.qrange = np.full((m.nq, 2), [-1e9, 1e9])
        for j in range(m.njnt):
            if m.jnt_type[j] in (2, 3) and m.jnt_limited[j]:
                self.qrange[m.jnt_qposadr[j]] = m.jnt_range[j]
        self.jacp = np.zeros((3, m.nv)); self.jacr = np.zeros((3, m.nv))
        self.armlen = {s: np.linalg.norm(self.d.xpos[self.b['ulna_' + s]] - self.d.xpos[self.b['humerus_' + s]]) for s in 'rl'}
        self.sens = {}
        self.sens_drop()
        self.reset()

    # ---------------- helpers
    def reset(self):
        self.d.qpos[:] = self.q0; self.d.qvel[:] = 0

    def settle(self):
        project_joint_couplings(self.cp, self.d.qpos)
        mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)

    def sens_drop(self):
        """Sensitivity for the shoulder drop (m/rad): change of humerus height (trunk 'up' axis)."""
        d = self.d
        self.reset(); self.settle()
        for s in 'rl':
            a = self.qadr[('drop', s)]
            Rt = d.xmat[self.b['torso']].reshape(3, 3)
            h0 = Rt[:, 1] @ d.xpos[self.b['humerus_' + s]]
            q = d.qpos.copy(); d.qpos[a] += 0.05
            mujoco.mj_kinematics(self.m, d)   # NOTE: no projection is applied
            h1 = Rt[:, 1] @ d.xpos[self.b['humerus_' + s]]
            d.qpos[:] = q; mujoco.mj_kinematics(self.m, d)
            self.sens[s] = (h1 - h0) / 0.05
        self.reset(); self.settle()

    def set_root(self, P, Rf):
        Rroot = Rf @ S_REF.T
        q = np.zeros(4); mujoco.mju_mat2Quat(q, Rroot.reshape(-1))
        self.d.qpos[0:3] = P - Rroot @ self.off0
        self.d.qpos[3:7] = q

    def frame_world(self, s, y, h):
        return ORIGIN + s * self.dv + y * self.ev + h * self.nv_

    def rframe(self, psi, rho, tau):
        return self.B @ Ry(psi) @ Rx(rho) @ Rz(tau)

    # ---------------- DLS steps
    def _dls(self, J, e, lam, clip):
        dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(J.shape[0]), e)
        return np.clip(dq, -clip, clip)

    def _apply(self, adrs, dq):
        q = self.d.qpos
        for a, v in zip(adrs, dq):
            q[a] = np.clip(q[a] + v, self.qrange[a, 0], self.qrange[a, 1])

    def step_trunk(self, Rt):
        d = self.d
        Rc = d.xmat[self.b['torso']].reshape(3, 3)
        e = rot_err(Rc, Rt)
        mujoco.mj_jacBody(self.m, d, self.jacp, self.jacr, self.b['torso'])
        J = self.jacr[:, self.trunk_dof]
        self._apply(self.trunk_q, self._dls(J, e, 0.02, 0.2))

    def step_arm(self, side, dir_local):
        d = self.d
        Rt = d.xmat[self.b['torso']].reshape(3, 3)
        hum = d.xpos[self.b['humerus_' + side]]
        tgt = hum + self.armlen[side] * (Rt @ dir_local)
        e = tgt - d.xpos[self.b['ulna_' + side]]
        mujoco.mj_jacBody(self.m, d, self.jacp, self.jacr, self.b['ulna_' + side])
        J = self.jacp[:, self.dof[('arm', side)]]
        self._apply(self.qadr[('arm', side)], self._dls(J, e, 0.03, 0.3))

    def step_leg(self, side, pos, Rtgt, wrot=0.4):
        d = self.d; b = self.b['calcn_' + side]
        ep = pos - d.xpos[b]
        er = rot_err(d.xmat[b].reshape(3, 3), Rtgt)
        mujoco.mj_jacBody(self.m, d, self.jacp, self.jacr, b)
        dofs = self.dof[('leg', side)]
        J = np.vstack([self.jacp[:, dofs], wrot * self.jacr[:, dofs]])
        e = np.concatenate([ep, wrot * er])
        self._apply(self.qadr[('leg', side)], self._dls(J, e, 0.05, 0.2))
        return np.linalg.norm(ep), np.linalg.norm(er)

    def foot_target_R(self, side, alpha):
        f = np.cos(alpha) * self.dv + np.sin(alpha) * self.nv_
        u = -np.sin(alpha) * self.dv + np.cos(alpha) * self.nv_
        r = -self.ev
        return np.column_stack([f, u, r]) @ S_REF.T @ self.X0['calcn_' + side]

    # ---------------- main per frame solution
    def solve(self, fr, n_iter=5):
        """fr: dict -> pelvis (P_world, psi, rho, tau), torso (pitch_rel_slope, lat_left, heading),
                arms (phi_r, phi_l, elbow), feet (pos_r, alpha_r, pos_l, alpha_l), drop (m)"""
        d = self.d; m = self.m
        Rf = self.rframe(fr['psi'], fr['rho'], fr['tau'])
        self.set_root(fr['P'], Rf)
        Rt_t = self.B @ Ry(fr['t_head']) @ Rx(-fr['t_lat']) @ Rz(-fr['t_pitch']) @ S_REF.T @ self.X0['torso']
        eps0 = 0.15
        dirs = {}
        for s, ph, sg in (('r', fr['phi_r'], 1.0), ('l', fr['phi_l'], -1.0)):
            dv = np.array([np.sin(ph), -np.cos(ph) * np.cos(eps0), sg * np.cos(ph) * np.sin(eps0)])
            dirs[s] = dv / np.linalg.norm(dv)
            d.qpos[self.qadr[('elbow', s)]] = fr['elbow_' + s]
        Rtf = {s: self.foot_target_R(s, fr['alpha_' + s]) for s in 'rl'}
        self.settle()
        for it in range(n_iter):
            self.step_trunk(Rt_t); self.settle()
            for s in 'rl':
                self.step_arm(s, dirs[s])
            self.settle()
            for s in 'rl':
                self.step_leg(s, fr['pos_' + s], Rtf[s])
            self.settle()
        # final alignment: shoulder drop (AFTER the projection)
        if fr['drop'] != 0:
            for s in 'rl':
                d.qpos[self.qadr[('drop', s)]] += -fr['drop'] / self.sens[s]
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        ep = np.array([np.linalg.norm(fr['pos_' + s] - d.xpos[self.b['calcn_' + s]]) for s in 'rl'])
        er = np.array([np.linalg.norm(rot_err(d.xmat[self.b['calcn_' + s]].reshape(3, 3), Rtf[s])) for s in 'rl'])
        return ep, er

    # ---------------- metrics
    METRICS = ['torso_pitch_g', 'torso_pitch_slope', 'torso_lat_left', 'torso_heading', 'pelvis_pitch_g',
               'pelvis_roll_left', 'pelvis_heading', 'trunk_vec_pitch_g', 'lumbar_flex_q', 'lumbar_lat_q',
               'lumbar_rot_q', 'head_pitch_g', 'shoulder_roll', 'shoulder_h_rel', 'com_s', 'com_y', 'com_h',
               'arm_swing_r', 'arm_swing_l', 'ik_pos_err_r_mm', 'ik_pos_err_l_mm', 'ik_rot_err_deg']

    def metrics(self, ep, er):
        d = self.d; b = self.b
        def pl(R):
            f, u = R[:, 0], R[:, 1]
            return (np.degrees(np.arctan2(-u[1], u[2])), np.degrees(np.arctan2(u[0], u[2])),
                    np.degrees(np.arctan2(f[0], -f[1])))
        Rt = d.xmat[b['torso']].reshape(3, 3); Rp = d.xmat[b['pelvis']].reshape(3, 3)
        Rh = d.xmat[b['head']].reshape(3, 3)
        tp, tl, th = pl(Rt); pp, pr, ph = pl(Rp); hp, _, _ = pl(Rh)
        hipmid = 0.5 * (d.xpos[b['femur_r']] + d.xpos[b['femur_l']])
        v = d.xpos[b['head']] - hipmid
        tv = np.degrees(np.arctan2(-v[1], v[2]))
        hr, hl = d.xpos[b['humerus_r']], d.xpos[b['humerus_l']]
        sv = hl - hr
        sroll = np.degrees(np.arctan2(sv[2], sv[0]))
        shh = 0.5 * (hr + hl) @ self.nv_ - d.xpos[b['pelvis']] @ self.nv_
        com = d.subtree_com[1] - d.xpos[b['pelvis']]
        cs, cy, ch = com @ self.dv, com @ self.ev, com @ self.nv_
        sw = []
        for s in 'rl':
            vv = Rt.T @ (d.xpos[b['ulna_' + s]] - d.xpos[b['humerus_' + s]])
            sw.append(np.degrees(np.arctan2(vv[0], -vv[1])))
        q = d.qpos
        return np.array([tp, tp + np.degrees(self.th), tl, th, pp, pr, ph, tv,
                         np.degrees(q[self.trunk_q[0]]), np.degrees(q[self.trunk_q[1]]), np.degrees(q[self.trunk_q[2]]),
                         hp, sroll, shh, cs, cy, ch, sw[0], sw[1], ep[0] * 1000, ep[1] * 1000,
                         np.degrees(max(er))], np.float32)
