"""Synthetic sensors: IMU (acceleration / gyro derived from kinematics + noise / bias / misalignment) and sEMG (template based).
sEMG is generated not from kinematics but only from the gait phase and the fatigue state (template). This is an assumption."""
import config
import numpy as np
from scipy.signal import savgol_filter

G = config.G
IMU_ACC_NOISE = 0.02     # m/s^2 (white, 1-sigma)
IMU_GYR_NOISE = 0.005    # rad/s
IMU_ACC_BIAS_RW = 2e-4   # m/s^2/sqrt(s)
IMU_GYR_BIAS_RW = 2e-5   # rad/s/sqrt(s)
IMU_MISALIGN_DEG = 1.0
NOISE_SCALE = 1.0       # noise multiplier for domain randomization

def imu_from_kinematics(pos, R, dt=1 / config.FS):
    """pos: (n,S,3) world position, R: (n,S,3,3) sensor->world. Returns acc (n,S,3) specific force, gyro (n,S,3) in the body frame."""
    a = savgol_filter(pos, 11, 3, deriv=2, delta=dt, axis=0)
    g = np.array([0, 0, G])
    acc = np.einsum('nskl,nsk->nsl', R, a + g)                  # R^T (a + g)
    dR = savgol_filter(R, 9, 3, deriv=1, delta=dt, axis=0)
    Om = np.einsum('nskl,nskj->nslj', R, dR)                    # R^T dR
    gyr = np.stack([Om[..., 2, 1], Om[..., 0, 2], Om[..., 1, 0]], -1)
    return acc.astype(np.float32), gyr.astype(np.float32)

def _rotvec(v):
    th = np.linalg.norm(v); 
    if th < 1e-12: return np.eye(3)
    k = v / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K

def add_imu_noise(acc, gyr, seed):
    """White noise + bias random walk + constant misalignment. Returns acc_noisy, gyr_noisy."""
    rng = np.random.default_rng(seed + 77)
    n, S, _ = acc.shape; dt = 1 / config.FS
    an = np.empty_like(acc); gn = np.empty_like(gyr)
    for s in range(S):
        Rm = _rotvec(np.radians(IMU_MISALIGN_DEG) * rng.standard_normal(3))
        ba = np.cumsum(IMU_ACC_BIAS_RW * np.sqrt(dt) * rng.standard_normal((n, 3)), 0) + 0.02 * rng.standard_normal(3)
        bg = np.cumsum(IMU_GYR_BIAS_RW * np.sqrt(dt) * rng.standard_normal((n, 3)), 0) + 0.002 * rng.standard_normal(3)
        an[:, s] = acc[:, s] @ Rm.T + ba * NOISE_SCALE + IMU_ACC_NOISE * NOISE_SCALE * rng.standard_normal((n, 3))
        gn[:, s] = gyr[:, s] @ Rm.T + bg * NOISE_SCALE + IMU_GYR_NOISE * NOISE_SCALE * rng.standard_normal((n, 3))
    return an, gn

# ------------------------------------------------------------------ sEMG
WIN = 250                 # 250 ms @ 1 kHz
NF = WIN // 2 + 1
FREQ = np.fft.rfftfreq(WIN, 1 / config.FS_EMG)
BAND = (FREQ >= 20) & (FREQ <= 450)

def _norm_const():
    rng = np.random.default_rng(0)
    psd = np.exp(-(FREQ - 100) ** 2 / (2 * 45 ** 2)) * BAND
    X = np.sqrt(psd) * (rng.standard_normal((4000, NF)) + 1j * rng.standard_normal((4000, NF)))
    x = np.fft.irfft(X, WIN, axis=1)
    return x.var() * WIN ** 2 / psd.sum()
_C = _norm_const()

def emg_stage(plan, scen, subj, F_t, F_m, seed, save_raw=False):
    """Returns dict(feat (nwin,22,3) [RMS,MDF,MNF], t (nwin,), raw (optional)). F_m (T,22) at 1 Hz."""
    rng = np.random.default_rng(seed + 55)
    from fatigue_model import muscle_list, mean_activation
    ml = muscle_list()
    tp = plan['t']; Phi = {'r': plan['PhiR'], 'l': plan['PhiL']}
    T = tp[-1]; nwin = int(T / 0.25)
    nsamp = nwin * WIN
    ts = np.arange(nsamp) / config.FS_EMG
    tw = (np.arange(nwin) + 0.5) * 0.25
    # slow modulators (100 Hz -> 1 kHz)
    spd = np.interp(ts, tp, np.convolve(plan['speed'], np.ones(100) / 100, 'same'))
    spd_ratio = np.clip(spd / max(np.median(plan['speed']), 1e-3), 0.4, 1.4)
    armr = np.interp(ts, tp, plan['arm_amp_cmd']) / scen.arm_amp
    leandev = np.interp(ts, tp, plan['lean_cmd_deg']) - scen.lean_g
    actev = np.ones(nsamp)
    for e in plan['events']:
        if e['type'] == 'load_carry':
            from gait import event_env
            actev += 0.15 * event_env(e, ts)
    massf = (subj.mass / 80.0) ** 0.5 / subj.strength_mul
    feat = np.zeros((nwin, len(ml), 3), np.float32)
    raw = np.zeros((nsamp, len(ml)), np.float32) if save_raw else None
    mains_ph = rng.uniform(0, 2 * np.pi, len(ml))
    for c, (base, side, name) in enumerate(ml):
        Fc = np.interp(tw, F_t, F_m[:, c])
        Fs = np.interp(ts, F_t, F_m[:, c])
        ph = np.interp(ts, tp, Phi[side]) % 1.0
        env = np.zeros(nsamp)
        for (pk, w, amp) in config.EMG_BURSTS[base]:
            dphi = (ph - pk + 0.5) % 1.0 - 0.5
            env += amp * np.exp(-0.5 * (dphi / w) ** 2)
        inc = scen.incline_factor.get(base, 1.0) if scen.grade > 0 else 1.0
        mod = np.ones(nsamp)
        if base in ('DELT2', 'BIClong', 'TRIlong'): mod = armr
        elif base == 'LTpL_L3': mod = np.clip(1 + 0.04 * leandev, 0.3, 3)
        else: mod = spd_ratio ** 0.7
        env = (0.02 + env * (1 + config.EMG_FATIGUE['rms_gain'] * Fs) * inc * actev * massf * mod)
        # sensor gain drift (random walk, about +-4 percent / 30 min)
        gain = np.exp(np.cumsum(0.001 * np.sqrt(1.0 / config.FS_EMG * 1000) * rng.standard_normal(nsamp // 1000 + 1)))
        env = env * np.interp(ts, np.arange(len(gain)), gain)
        # spectral template
        fc = 100 * (1 - config.EMG_FATIGUE['mdf_shift'] * Fc); sg = 45 * (1 - 0.1 * Fc)
        psd = np.exp(-(FREQ[None] - fc[:, None]) ** 2 / (2 * sg[:, None] ** 2)) * BAND[None]
        X = np.sqrt(psd) * (rng.standard_normal((nwin, NF)) + 1j * rng.standard_normal((nwin, NF)))
        x = np.fft.irfft(X, WIN, axis=1) * (WIN / np.sqrt(_C * psd.sum(1, keepdims=True)))
        x = x.reshape(-1) * env
        x += 0.005 * rng.standard_normal(nsamp) + 0.01 * np.sin(2 * np.pi * 50 * ts + mains_ph[c])
        if save_raw: raw[:, c] = x
        xw = x.reshape(nwin, WIN)
        P = np.abs(np.fft.rfft(xw, axis=1)) ** 2 * BAND[None]
        rms = np.sqrt((xw ** 2).mean(1))
        mnf = (P * FREQ[None]).sum(1) / np.maximum(P.sum(1), 1e-20)
        cs = np.cumsum(P, 1); mdf = FREQ[np.argmax(cs >= 0.5 * cs[:, -1:], axis=1)]
        feat[:, c, 0] = rms; feat[:, c, 1] = mdf; feat[:, c, 2] = mnf
    return dict(feat=feat, t=tw, raw=raw, names=[x[2] for x in ml])
