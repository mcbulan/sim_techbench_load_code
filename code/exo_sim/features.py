"""Produces window features and labels from a raw h5 session (only sensor data is input).

Input : IMU (13 sensors, noisy, 100 Hz) and sEMG features (22 channels, 0.25 s window: RMS, MDF, MNF)
Output: npz  (window length WIN_S, hop HOP_S)
  imu   (nw, 13, 6)  : mean acceleration unit vector (3, posture angle), oscillation amplitude (deg), gyroscope RMS, dynamic acceleration RMS
  emg   (nw, 22, 3)  : window mean of log RMS, MDF, MNF
  glob  (nw, 2)      : step duration and step regularity (autocorrelation of the pelvis acceleration)
  F, F_fore, fat_state, cause, pose_aux, t_end ... labels (only for training and evaluation)
Usage:  python features.py runs/x/session.h5 out.npz
"""
import sys, json
import numpy as np
import h5py

FS = 100
WIN_S, HOP_S = 5.0, 2.5
FORE_S = 60.0           # forecast horizon (s)
ONSET_F = 0.2           # fatigue onset threshold

IMU_NAMES = ['head', 'torso', 'pelvis', 'humerus_r', 'humerus_l', 'forearm_r', 'forearm_l', 'thigh_r', 'thigh_l',
             'shank_r', 'shank_l', 'foot_r', 'foot_l']
# qpos columns (myofullbody): hip, knee, elbow
Q_HIP_R, Q_KNEE_R, Q_HIP_L, Q_KNEE_L, Q_ELB_R, Q_ELB_L = 101, 106, 115, 120, 39, 77


def imu_window_feats(acc, gyr):
    """acc, gyr: (L, 13, 3) -> (13, 6)."""
    L = acc.shape[0]
    am = acc.mean(0)
    u = am / (np.linalg.norm(am, axis=1, keepdims=True) + 1e-9)
    # oscillation amplitude from the gyroscope integral (constant offset is removed as a linear trend)
    g = gyr - gyr.mean(0, keepdims=True)
    ang = np.cumsum(g, axis=0) / FS
    tt = np.linspace(-1, 1, L)[:, None, None]
    ang = ang - ang.mean(0, keepdims=True)
    slope = (ang * tt).sum(0, keepdims=True) / (tt ** 2).sum()
    ang = ang - slope * tt
    amp = np.zeros(acc.shape[1])
    for s in range(acc.shape[1]):
        c = np.cov(ang[:, s, :].T)
        amp[s] = np.degrees(np.sqrt(2.0 * max(np.linalg.eigvalsh(c)[-1], 0.0)))
    grms = np.sqrt((g ** 2).sum(2).mean(0))
    arms = np.sqrt(((acc - am[None]) ** 2).sum(2).mean(0))
    return np.concatenate([u, amp[:, None], grms[:, None], arms[:, None]], axis=1)


def gait_feats(acc_p):
    """acc_p: (L,3) pelvis acceleration. Returns: step duration (s), step regularity (0-1)."""
    x = np.linalg.norm(acc_p - acc_p.mean(0), axis=1)
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / (ac[0] + 1e-9)
    lo, hi = int(0.35 * FS), int(0.8 * FS)      # the pelvis acceleration norm is dominated by the step frequency (about 0.5 s)
    k = lo + int(np.argmax(ac[lo:hi]))
    return np.array([k / FS, ac[k]])


def emg_window_feats(ef, t_emg, t0, t1):
    m = (t_emg >= t0) & (t_emg < t1)
    e = ef[m]                                  # (k, 22, 3)
    if len(e) == 0:
        return np.zeros((ef.shape[1], 3))
    return np.stack([np.log(e[:, :, 0].mean(0) + 1e-9), e[:, :, 1].mean(0), e[:, :, 2].mean(0)], axis=1)


def pose_aux(M, q, names, a, b):
    """Node wise pose targets (degrees): (6, 3). Node order: R-arm, L-arm, R-leg, L-leg, trunk, head."""
    ix = {n: j for j, n in enumerate(names)}
    rng = lambda x: float(x.max() - x.min())
    sl = slice(a, b)
    d = np.degrees
    out = np.zeros((6, 3)); mask = np.zeros((6, 3))
    out[0] = [M[sl, ix['arm_swing_r']].mean(), rng(M[sl, ix['arm_swing_r']]), d(q[sl, Q_ELB_R]).mean()]
    out[1] = [M[sl, ix['arm_swing_l']].mean(), rng(M[sl, ix['arm_swing_l']]), d(q[sl, Q_ELB_L]).mean()]
    out[2] = [d(q[sl, Q_HIP_R]).mean(), rng(d(q[sl, Q_HIP_R])), rng(d(q[sl, Q_KNEE_R]))]
    out[3] = [d(q[sl, Q_HIP_L]).mean(), rng(d(q[sl, Q_HIP_L])), rng(d(q[sl, Q_KNEE_L]))]
    out[4] = [M[sl, ix['torso_pitch_g']].mean(), rng(M[sl, ix['torso_lat_left']]), M[sl, ix['pelvis_pitch_g']].mean()]
    out[5] = [M[sl, ix['head_pitch_g']].mean(), 0.0, 0.0]
    mask[:5] = 1; mask[5, 0] = 1
    return out, mask


def extract(h5path, out):
    with h5py.File(h5path, 'r') as h:
        acc = h['imu/acc'][:]; gyr = h['imu/gyro'][:]
        ef = h['emg/feat'][:]; t_emg = h['emg/t'][:]
        F = h['labels/F'][:]; ev = h['labels/event_class'][:]; evt = h['labels/event_type'][:]
        M = h['metrics/data'][:]; q = h['qpos'][:]
        mnames = json.loads(h['metrics'].attrs['names'])
        attrs = dict(grade=float(h.attrs['grade']), scenario=str(h.attrs['scenario']), subject=str(h.attrs['subject']),
                     events=str(h.attrs['events']), kappa=float(h.attrs['kappa']),
                     fatigue_off=int(h.attrs.get('fatigue_off', 0)), events_mode=str(h.attrs.get('events_mode', 'default')),
                     effects=str(h.attrs.get('effects', '{}')))
    n = acc.shape[0]
    L, H = int(WIN_S * FS), int(HOP_S * FS)
    starts = np.arange(0, n - L + 1, H)
    nw = len(starts)
    imu = np.zeros((nw, 13, 6), np.float32); glob = np.zeros((nw, 2), np.float32); emg = np.zeros((nw, 22, 3), np.float32)
    lab = dict(F=np.zeros(nw), F_fore=np.zeros(nw), fore_mask=np.zeros(nw), cause=np.zeros(nw, np.int8),
               evtype=np.zeros(nw, np.int8), t_end=np.zeros(nw))
    pose = np.zeros((nw, 6, 3), np.float32); pmask = np.zeros((nw, 6, 3), np.float32)
    for k, a in enumerate(starts):
        b = a + L
        imu[k] = imu_window_feats(acc[a:b], gyr[a:b])
        glob[k] = gait_feats(acc[a:b, 2])
        emg[k] = emg_window_feats(ef, t_emg, a / FS, b / FS)
        lab['F'][k] = F[b - 1]
        kf = b - 1 + int(FORE_S * FS)
        lab['F_fore'][k] = F[min(kf, n - 1)]; lab['fore_mask'][k] = 1.0 if kf < n else 0.0
        lab['cause'][k] = np.bincount(ev[a:b]).argmax()
        lab['evtype'][k] = np.bincount(evt[a:b]).argmax()
        lab['t_end'][k] = b / FS
        pose[k], pmask[k] = pose_aux(M, q, mnames, a, b)
    lab['fat_state'] = (lab['F'] >= ONSET_F).astype(np.int8)
    above = np.where(F >= ONSET_F)[0]
    onset_t = float(above[0] / FS) if len(above) else -1.0
    np.savez_compressed(out, imu=imu, emg=emg, glob=glob, pose=pose, pmask=pmask, onset_t=onset_t, attrs=json.dumps(attrs),
                        **lab)
    return nw, onset_t


if __name__ == '__main__':
    print(extract(sys.argv[1], sys.argv[2]))
