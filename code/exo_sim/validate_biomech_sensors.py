"""Biomechanical consistency and sensor examples (peer assessment, outputs 2 and 3).
Input: val/A_none (no fatigue) and val/D_high (high fatigue), 8 min flat walking, no events.
Output: figs_validation/fig2_joints_activation_over_time.png, fig3_semg_imu_samples.png, val/biomech_summary.json"""
import h5py, json, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

def welch(x, fs, nperseg=256):
    """Simple Welch PSD (Hann, 50 percent overlap), does not require scipy.signal."""
    w = np.hanning(nperseg); step = nperseg // 2
    segs = np.array([x[i:i + nperseg] * w for i in range(0, len(x) - nperseg + 1, step)])
    P = (np.abs(np.fft.rfft(segs, axis=1)) ** 2).mean(0) / (fs * (w ** 2).sum())
    return np.fft.rfftfreq(nperseg, 1 / fs), P

OUT = '/home/sandbox/figs_validation'
FS = 100; FSE = 1000
Q = dict(hip_r=101, knee_r=106, ank_r=109, hip_l=115, knee_l=120, ank_l=123)
def load(tag):
    f = glob.glob(f'val/{tag}/*.h5')[0]; h = h5py.File(f, 'r')
    d = dict(h=h, q=h['qpos'][:], t=h['time'][:], st=h['strikes/t'][:], foot=h['strikes/foot'][:], slen=h['strikes/len'][:],
             emgfeat=h['emg/feat'][:], emgt=h['emg/t'][:], emgnames=json.loads(h['emg'].attrs['names']), F=h['labels/F'][:],
             speed=h['plan/speed'][:], lean=h['plan/lean_cmd_deg'][:], arm=h['plan/arm_amp_cmd'][:], drop=h['plan/drop'][:])
    d['strides'] = pd.read_csv(f.replace('.h5', '_strides.csv')); return d
D = {k: load(k) for k in ('A_none', 'D_high')}

def stride_rom(d, side):
    """For each stride (two consecutive strikes of the same foot): hip / knee / ankle ROM and mean (degrees)."""
    sel = d['foot'] == (0 if side == 'r' else 1); ts = d['st'][sel]; tt = d['t']; out = []
    for a, b in zip(ts[:-1], ts[1:]):
        m = (tt >= a) & (tt < b)
        if m.sum() < 20: continue
        row = [a]
        for j in ('hip', 'knee', 'ank'):
            x = np.degrees(d['q'][m, Q[f'{j}_{side}']]); row += [x.max() - x.min(), x.mean()]
        out.append(row)
    return pd.DataFrame(out, columns=['t', 'hip_rom', 'hip_mean', 'knee_rom', 'knee_mean', 'ank_rom', 'ank_mean'])
for k, d in D.items():
    d['rom_r'] = stride_rom(d, 'r'); d['rom_l'] = stride_rom(d, 'l')

def stride_curve(d, joint, side, t0, t1, n=101):
    sel = d['foot'] == (0 if side == 'r' else 1); ts = d['st'][sel]; cur = []
    for a, b in zip(ts[:-1], ts[1:]):
        if a < t0 or b > t1: continue
        m = (d['t'] >= a) & (d['t'] < b)
        x = np.degrees(d['q'][m, Q[f'{joint}_{side}']]); cur.append(np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(x)), x))
    return np.array(cur)

summ = {}
def win(df, t0, t1, c): s = df[(df.t >= t0) & (df.t < t1)][c]; return float(s.mean())
for k, d in D.items():
    s = d['strides']; r = {}
    for c in ('step_len_m', 'cadence_spm', 'arm_swing_amp_deg', 'torso_pitch_g_deg'):
        r[c] = dict(first_min=win(s.rename(columns={'t_s': 't'}), 0, 60, c), last_min=win(s.rename(columns={'t_s': 't'}), 420, 480, c))
    r['speed_mps'] = dict(first_min=float(d['speed'][:6000].mean()), last_min=float(d['speed'][-6000:].mean()))
    for c in ('hip_rom', 'knee_rom', 'ank_rom', 'hip_mean', 'knee_mean', 'ank_mean'):
        r[c + '_right'] = dict(first_min=win(d['rom_r'], 0, 60, c), last_min=win(d['rom_r'], 420, 480, c))
        r[c + '_left'] = dict(first_min=win(d['rom_l'], 0, 60, c), last_min=win(d['rom_l'], 420, 480, c))
    # step length right-left symmetry index (%): |R-L| / (0.5 (R+L)) * 100
    L = d['slen']; f = d['foot']; tt = d['st']
    for nm, (a, b) in (('first_min', (0, 60)), ('last_min', (420, 480))):
        m = (tt >= a) & (tt < b); R_ = L[m & (f == 0)].mean(); L_ = L[m & (f == 1)].mean()
        r.setdefault('step_symmetry_index_pct', {})[nm] = float(abs(R_ - L_) / (0.5 * (R_ + L_)) * 100)
    # sEMG
    fe = d['emgfeat']; et = d['emgt']; e0 = fe[et < 60].mean(0); e1 = fe[et >= 420].mean(0)
    r['emg_rms_ratio'] = {n: float(e1[i, 0] / e0[i, 0]) for i, n in enumerate(d['emgnames'])}
    r['emg_mdf_ratio'] = {n: float(e1[i, 1] / e0[i, 1]) for i, n in enumerate(d['emgnames'])}
    summ[k] = r
json.dump(summ, open('val/biomech_summary.json', 'w'), indent=1)

# ------------------------------------------------ Figure 2
fig, ax = plt.subplots(3, 3, figsize=(14, 11), dpi=120)
sty = {'A_none': ('k', '-', 'A: no fatigue'), 'D_high': ('0.4', '--', 'D: high fatigue')}
def binned(t, y, nb=8): 
    e = np.linspace(0, 480, nb + 1); return 0.5 * (e[1:] + e[:-1]) / 60, np.array([np.nanmean(y[(t >= a) & (t < b)]) for a, b in zip(e[:-1], e[1:])])
panels = [('step_len_m', 'step length (m)'), ('cadence_spm', 'cadence (steps/min)'), ('torso_pitch_g_deg', 'trunk tilt (degrees)'), ('arm_swing_amp_deg', 'arm swing amplitude (degrees)')]
for i, (c, lab) in enumerate(panels):
    a = ax.flat[i]
    for k, d in D.items():
        x, y = binned(d['strides'].t_s.values, d['strides'][c].values); a.plot(x, y, color=sty[k][0], ls=sty[k][1], marker='o', ms=3, label=sty[k][2])
    a.set_title(f'({"abcd"[i]}) {lab}'); a.set_xlabel('time (min)'); a.legend(fontsize=7)
for i, (j, lab) in enumerate((('hip', 'hip'), ('knee', 'knee'), ('ank', 'ankle'))):
    a = ax.flat[4 + i]
    for k, d in D.items():
        for side, mk in (('r', 'o'), ('l', 's')):
            df = d[f'rom_{side}']; x, y = binned(df.t.values, df[f'{j}_rom'].values)
            a.plot(x, y, color=sty[k][0], ls=sty[k][1], marker=mk, ms=3, label=f'{sty[k][2][:1]} {"right" if side == "r" else "left"}')
    a.set_title(f'({"efg"[i]}) {lab} range of motion (degrees)'); a.set_xlabel('time (min)'); a.legend(fontsize=6, ncol=2)
a = ax.flat[7]
musc = ['glmax1_r', 'vaslat_r', 'recfem_r', 'bflh_r', 'gaslat_r', 'soleus_r', 'tibant_r']
xx = np.arange(len(musc)); w = 0.38
for n, (k, d) in enumerate(D.items()):
    a.bar(xx + (n - 0.5) * w, [summ[k]['emg_rms_ratio'][m] for m in musc], w, color=sty[k][0] if n == 0 else '0.7', label=sty[k][2])
a.axhline(1, color='k', lw=0.6); a.set_xticks(xx); a.set_xticklabels([m[:-2] for m in musc], rotation=45, fontsize=7)
a.set_title('(h) sEMG RMS ratio (last min / first min)'); a.legend(fontsize=7)
a = ax.flat[8]
for n, (k, d) in enumerate(D.items()):
    a.bar(xx + (n - 0.5) * w, [summ[k]['emg_mdf_ratio'][m] for m in musc], w, color=sty[k][0] if n == 0 else '0.7', label=sty[k][2])
a.axhline(1, color='k', lw=0.6); a.set_xticks(xx); a.set_xticklabels([m[:-2] for m in musc], rotation=45, fontsize=7); a.set_ylim(0.6, 1.1)
a.set_title('(i) sEMG median frequency ratio (last min / first min)'); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{OUT}/fig2_joints_activation_over_time.png')

# ------------------------------------------------ Figure 2b: hip/knee/ankle stride curves early vs late (D)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), dpi=120)
d = D['D_high']
for i, (j, lab) in enumerate((('hip', 'hip'), ('knee', 'knee'), ('ank', 'ankle'))):
    for (t0, t1, ls, nm) in ((0, 60, '-', 'first min'), (420, 480, '--', 'son dk')):
        c = stride_curve(d, j, 'r', t0, t1); ax[i].plot(np.linspace(0, 100, 101), c.mean(0), 'k' if ls == '-' else '0.45', ls=ls, label=nm)
        ax[i].fill_between(np.linspace(0, 100, 101), c.mean(0) - c.std(0), c.mean(0) + c.std(0), color='0.5', alpha=0.15)
    ax[i].set_title(f'{lab} (right), condition D'); ax[i].set_xlabel('gait cycle (%)'); ax[i].set_ylabel('degrees'); ax[i].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{OUT}/fig2b_joint_cycles_early_late.png')

# ------------------------------------------------ Figure 3: sEMG and IMU examples
fig, ax = plt.subplots(3, 2, figsize=(12, 10), dpi=120)
h = D['D_high']['h']; hA = D['A_none']['h']
raw = h['emg/raw']; names = D['D_high']['emgnames']; ci = names.index('soleus_r')
def seg(t0, dur=3.0): return raw[int(t0 * FSE):int((t0 + dur) * FSE), ci]
for n, (t0, lab, ls, col) in enumerate(((30, 'first min (F low)', '-', 'k'), (450, 'last min (F high)', '-', '0.4'))):
    ax[0, 0].plot(np.arange(3000) / FSE + 0 * t0, seg(t0) + (1 - n) * 0.0 + n * 0, color=col, lw=0.5, label=lab)
ax[0, 0].set_title('(a) raw sEMG example, right soleus (3 s), overlaid'); ax[0, 0].set_xlabel('s'); ax[0, 0].legend(fontsize=7)
for n, (t0, lab, col) in enumerate(((0, 'first min', 'k'), (420, 'son dk', '0.5'))):
    x = raw[int(t0 * FSE):int((t0 + 60) * FSE), ci]; f, P = welch(x, FSE, nperseg=256)
    ax[0, 1].semilogy(f, P, color=col, label=lab)
ax[0, 1].set_xlim(0, 500); ax[0, 1].set_title('(b) power spectrum, right soleus, D'); ax[0, 1].set_xlabel('Hz'); ax[0, 1].legend(fontsize=7)
ci2 = names.index('tibant_r')
for n, (t0, lab, col) in enumerate(((0, 'first min', 'k'), (420, 'son dk', '0.5'))):
    x = raw[int(t0 * FSE):int((t0 + 60) * FSE), ci2]; f, P = welch(x, FSE, nperseg=256); ax[1, 1].semilogy(f, P, color=col, label=lab)
ax[1, 1].set_xlim(0, 500); ax[1, 1].set_title('(d) power spectrum, right tibialis anterior, D'); ax[1, 1].set_xlabel('Hz'); ax[1, 1].legend(fontsize=7)
# sEMG envelope (RMS) soleus, first and last minute
fe = D['D_high']['emgfeat']; et = D['D_high']['emgt']
ax[1, 0].plot(et / 60, fe[:, ci, 0], color='k', lw=0.4); ax[1, 0].set_title('(c) 250 ms RMS, right soleus (D)'); ax[1, 0].set_xlabel('dk')
# IMU
inames = json.loads(h['imu'].attrs['names']); si = inames.index('shank_r')
for n, (t0, lab, col) in enumerate(((30, 'first min', 'k'), (450, 'son dk', '0.5'))):
    sl = slice(int(t0 * FS), int((t0 + 3) * FS))
    ax[2, 0].plot(np.arange(300) / FS, np.linalg.norm(h['imu/acc'][sl, si], axis=1), color=col, lw=0.8, label=lab + ' (noisy)')
    ax[2, 0].plot(np.arange(300) / FS, np.linalg.norm(h['imu/acc_clean'][sl, si], axis=1), color=col, lw=0.6, ls=':', label=lab + ' (clean)')
    ax[2, 1].plot(np.arange(300) / FS, h['imu/gyro'][sl, si, 1], color=col, lw=0.8, label=lab)
ax[2, 0].set_title('(e) right shank IMU acceleration norm (m/s^2)'); ax[2, 0].set_xlabel('s'); ax[2, 0].legend(fontsize=6)
ax[2, 1].set_title('(f) right shank IMU gyroscope, axis 2 (rad/s)'); ax[2, 1].set_xlabel('s'); ax[2, 1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{OUT}/fig3_semg_imu_samples.png')
print(json.dumps({k: {kk: vv for kk, vv in v.items() if not kk.startswith('emg')} for k, v in summ.items()}, indent=1))
print('EMG RMS ratio D', {k: round(v, 2) for k, v in summ['D_high']['emg_rms_ratio'].items()})
print('EMG MDF ratio D', {k: round(v, 2) for k, v in summ['D_high']['emg_mdf_ratio'].items()})
print('EMG RMS ratio A', {k: round(v, 2) for k, v in list(summ['A_none']['emg_rms_ratio'].items())[:7]})
