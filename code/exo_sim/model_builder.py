"""Model construction: MyoFullBody + sensor beads (blue=IMU, red=sEMG) + sloped ground.
Run: python model_builder.py --outdir out --grade 0.07 --mass 80"""
import config  # thread env settings
import argparse, json, os
import numpy as np, mujoco, myo_sim

ORIGIN = np.array([-0.025, 0.214, 0.0])   # ground reference point O

IMU_LOCAL = {   # preferred positions in the trunk local frame (x forward, y up, z right), the lateral offset is added in the world frame
    'head': (0.02, 0.11, 0.0), 'torso': (0.09, 0.25, 0.0), 'pelvis': (-0.10, 0.03, 0.0),
    'foot_r': (0.07, 0.045, 0.0), 'foot_l': (0.07, 0.045, 0.0),
}
IMU_CHILD = {'humerus_r': 'ulna_r', 'humerus_l': 'ulna_l', 'forearm_r': 'lunate_r', 'forearm_l': 'lunate_l',
             'thigh_r': 'tibia_r', 'thigh_l': 'tibia_l', 'shank_r': 'talus_r', 'shank_l': 'talus_l'}

def muscle_name(base, side):
    arm = base in ('DELT2', 'BIClong', 'TRIlong')
    if arm:
        return base if side == 'r' else base + '_l'
    return f'{base}_{side}'

def tendon_sites(m, act_id):
    t = m.actuator_trnid[act_id, 0]
    adr, num = m.tendon_adr[t], m.tendon_num[t]
    sites = [m.wrap_objid[adr + k] for k in range(num) if m.wrap_type[adr + k] == mujoco.mjtWrap.mjWRAP_SITE]
    return sites

def build(outdir, mass=80.0, grade=0.07, subject_name='ref', beads=True):
    os.makedirs(outdir, exist_ok=True)
    spec = myo_sim.load_spec(config.MODEL_NAME)
    m0 = spec.compile(); d0 = mujoco.MjData(m0)
    mujoco.mj_resetDataKeyframe(m0, d0, 0); mujoco.mj_forward(m0, d0)
    bid = lambda n: mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, n)
    meta = {'imu': [], 'emg': [], 'mass': mass, 'grade': grade}
    # ---- IMU placement
    for sname, bname in config.IMU_BODIES.items():
        b = bid(bname if sname != 'pelvis' else 'pelvis')
        R = d0.xmat[b].reshape(3, 3)
        if sname in IMU_LOCAL:
            loc = np.array(IMU_LOCAL[sname], float)
        else:
            c = bid(IMU_CHILD[sname]); loc = 0.5 * m0.body_pos[c].copy()
        if sname in IMU_CHILD or sname.startswith('foot'):
            side = -1.0 if sname.endswith('_r') else 1.0   # right = -X
            loc = loc + R.T @ np.array([side * 0.035, 0, 0])
        meta['imu'].append({'name': sname, 'body': mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_BODY, b), 'local': loc.tolist()})
    # ---- sEMG placement (mean of the tendon path)
    for side in ('r', 'l'):
        for base in config.EMG_MUSCLES:
            an = muscle_name(base, side)
            a = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_ACTUATOR, an)
            if a < 0: raise RuntimeError('muscle not found: ' + an)
            sites = tendon_sites(m0, a)
            P = np.array([d0.site_xpos[s] for s in sites]); p = P.mean(0)
            s_near = sites[int(np.argmin(np.linalg.norm(P - p, axis=1)))]
            b = m0.site_bodyid[s_near]
            R = d0.xmat[b].reshape(3, 3)
            meta['emg'].append({'name': f'{base}_{side}', 'muscle': an, 'act_id': int(a), 'base': base, 'side': side,
                                'body': mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_BODY, b),
                                'local': (R.T @ (p - d0.xpos[b])).tolist()})
    if beads:
        for item, (rad, rgba) in ((meta['imu'], (0.014, [0.1, 0.3, 1.0, 1.0])), (meta['emg'], (0.009, [1.0, 0.1, 0.1, 1.0]))):
            for s in item:
                body = spec.body(s['body'])
                body.add_geom(name='bead_' + s['name'] + ('_imu' if item is meta['imu'] else '_emg'),
                              type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[rad, 0, 0], pos=s['local'], rgba=rgba,
                              contype=0, conaffinity=0, density=0, group=1)
                body.add_site(name='site_' + s['name'] + ('_imu' if item is meta['imu'] else '_emg'), pos=s['local'], size=[0.003, 0, 0])
    spec.visual.global_.offwidth = 1280; spec.visual.global_.offheight = 960
    m = spec.compile()
    # mass scaling
    sc = mass / config.MODEL_MASS_REF
    m.body_mass[:] *= sc; m.body_inertia[:] *= sc
    # sloped ground: floor geom
    th = np.arctan(grade)
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
    al = -th
    m.geom_quat[gid] = [np.cos(al / 2), np.sin(al / 2), 0, 0]
    m.geom_pos[gid] = ORIGIN
    meta['floor_gid'] = int(gid)
    mjb = os.path.join(outdir, 'model.mjb'); mujoco.mj_saveModel(m, mjb)
    json.dump(meta, open(os.path.join(outdir, 'sensors.json'), 'w'), indent=1)
    return mjb, meta

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', default='out'); ap.add_argument('--mass', type=float, default=80.0)
    ap.add_argument('--grade', type=float, default=0.07)
    a = ap.parse_args()
    mjb, meta = build(a.outdir, a.mass, a.grade)
    print('model:', mjb, 'IMU', len(meta['imu']), 'sEMG', len(meta['emg']))
