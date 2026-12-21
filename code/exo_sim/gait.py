"""Walking plan: events (transient/permanent), fatigue modulators, step timeline, foot/pelvis/trunk/arm targets.
The output is 100 Hz target arrays along the slope axis (s: forward along the slope, y: left, h: slope normal).
All fatigue/event effect magnitudes are ASSUMPTIONS (config.FATIGUE)."""
import config
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import butter, filtfilt

D2R = np.pi / 180
PAD = 300  # 3 s buffer before and after the recording (100 Hz)
EVENT_ID = {'none': 0, 'speed_dip': 1, 'stumble': 2, 'trunk_twist': 3, 'arm_hold': 4,
            'load_carry': 5, 'limp': 6, 'speed_shift': 7, 'voluntary_slow': 8, 'arm_reduce': 9}
TRANSIENT = ['speed_dip', 'stumble', 'trunk_twist', 'arm_hold']
PERSISTENT = ['load_carry', 'limp', 'speed_shift', 'voluntary_slow', 'arm_reduce']
VOLUNTARY = ['voluntary_slow', 'arm_reduce']   # non fatigue, intentional permanent changes

# ------------------------------------------------------------------ events
def make_events(T, mode, seed):
    """mode: none|transient|default. Returns: list of events (dict)."""
    rng = np.random.default_rng(seed + 1000)
    ev = []
    if mode == 'none':
        return ev
    t = 60.0
    while True:
        t += 40.0 + rng.exponential(110.0)     # mean about 0.4 events/min, at least 40 s apart
        if t > T - 20: break
        typ = TRANSIENT[rng.integers(len(TRANSIENT))]
        dur = {'speed_dip': rng.uniform(8, 15), 'stumble': 3.0, 'trunk_twist': 4.0, 'arm_hold': 6.0}[typ]
        ev.append(dict(type=typ, cls=1, t0=float(t), dur=float(dur)))
        t += dur
    if mode in ('default', 'voluntary'):
        pool = PERSISTENT if mode == 'default' else VOLUNTARY
        typ = pool[rng.integers(len(pool))]
        t0 = float(rng.uniform(0.3, 0.6) * T)
        # avoid overlap with transient events
        ev = [e for e in ev if not (e['t0'] < t0 + 30 and e['t0'] + e['dur'] > t0 - 10)]
        ev.append(dict(type=typ, cls=2, t0=t0, dur=20.0))   # dur = ramp duration
    return ev

def event_env(e, t):
    """Raised cosine envelope [0,1]. Transient: 25% rise, 50% plateau, 25% fall. Permanent: ramp then constant."""
    x = t - e['t0']
    if e['cls'] == 2:
        return np.clip(0.5 - 0.5 * np.cos(np.pi * np.clip(x / e['dur'], 0, 1)), 0, 1)
    d = e['dur']; r = 0.25 * d
    up = 0.5 - 0.5 * np.cos(np.pi * np.clip(x / r, 0, 1))
    dn = 0.5 - 0.5 * np.cos(np.pi * np.clip((d - x) / r, 0, 1))
    return np.where((x >= 0) & (x <= d), np.minimum(up, dn), 0.0)

def act_mul_fn(events):
    lc = [e for e in events if e['type'] == 'load_carry']
    def f(t):
        return 1.0 + sum(0.15 * float(event_env(e, t)) for e in lc)
    return f

# ------------------------------------------------------------------ helper curves
def minjerk(s):
    s = np.clip(s, 0, 1); return 10 * s**3 - 15 * s**4 + 6 * s**5

def Rab(a, x, h):
    return x * np.cos(a) - h * np.sin(a), x * np.sin(a) + h * np.cos(a)

def foot_traj(tk, Xk, Fk, tg, step_clear=0.10, alpha_hs=0.2, Ck=None):
    """Single foot: tk (strikes), Xk (position), Fk (F at the strike). tg: time grid.
        Returns: s_calcn, h_calcn, alpha, Phi (continuous phase)."""
    idx = np.clip(np.searchsorted(tk, tg, side='right') - 1, 0, len(tk) - 2)
    ta, tb = tk[idx], tk[idx + 1]
    ph = np.clip((tg - ta) / (tb - ta), 0, 1)
    Xa, Xb, Fa = Xk[idx], Xk[idx + 1], Fk[idx]
    Ca = Fa if Ck is None else Ck[idx]
    toe_c = config.FATIGUE['toe_loss']; clr_c = config.FATIGUE['clear_loss']
    s = np.zeros_like(tg); h = np.zeros_like(tg); al = np.zeros_like(tg)
    a_to = -0.45 * (1 - toe_c * Fa)
    # 1) heel pivot 0-0.1
    m1 = ph < 0.1; u = ph[m1] / 0.1
    a1 = alpha_hs * 0.5 * (1 + np.cos(np.pi * u))
    dx, dh = Rab(a1, 0.03, 0.02)
    s[m1] = Xa[m1] - 0.03 + dx; h[m1] = dh; al[m1] = a1
    # 2) flat 0.1-0.4
    m2 = (ph >= 0.1) & (ph < 0.4)
    s[m2] = Xa[m2]; h[m2] = 0.02; al[m2] = 0.0
    # 3) toe pivot 0.4-0.6
    m3 = (ph >= 0.4) & (ph < 0.6); u = (ph[m3] - 0.4) / 0.2
    a3 = a_to[m3] * (u * u * (3 - 2 * u))
    dx, dh = Rab(a3, -0.179, 0.02)
    s[m3] = Xa[m3] + 0.179 + dx; h[m3] = dh; al[m3] = a3
    # 4) swing 0.6-1
    m4 = ph >= 0.6; sg = (ph[m4] - 0.6) / 0.4; w = minjerk(sg)
    dx, dh = Rab(a_to[m4], -0.179, 0.02)
    s0 = Xa[m4] + 0.179 + dx; h0 = dh
    dx, dh = Rab(alpha_hs, 0.03, 0.02)
    s1 = Xb[m4] - 0.03 + dx; h1 = dh
    clr = step_clear * (1 - clr_c * Ca[m4])
    s[m4] = s0 + (s1 - s0) * w
    h[m4] = h0 + (h1 - h0) * w + clr * np.sin(np.pi * sg) ** 2
    al[m4] = a_to[m4] + (alpha_hs - a_to[m4]) * w
    return s, h, al, idx + ph, ph

# ------------------------------------------------------------------ main plan
# Muscle groups (fatigue_model.muscle_list order: first 11 right, then 11 left muscles)
EMG_ORDER = list(config.EMG_MUSCLES)
GROUP_MUSCLES = dict(push=('gaslat', 'soleus', 'glmax1'), clear=('recfem', 'tibant'), quad=('vaslat', 'glmax1'), trunk=('LTpL_L3',))
W_GROUP = 0.5   # effect driver = (1-w) F_global + w F_group

def group_F(F_m, names):
    ix = [s * len(EMG_ORDER) + EMG_ORDER.index(n) for s in (0, 1) for n in names]
    return F_m[:, ix].mean(1)

def build_plan(scen, subj, T, F_t, F_g, events, seed, F_m=None):
    cfgF = config.FATIGUE
    rng = np.random.default_rng(seed)
    th = scen.theta
    tg = np.arange(-PAD, int(round(T * config.FS)) + PAD + 1) / config.FS
    N = len(tg)
    F = np.interp(tg, F_t, F_g)
    envs = {i: event_env(e, tg) for i, e in enumerate(events)}
    def ev_sum(types, fn=lambda w: w):
        out = np.zeros(N)
        for i, e in enumerate(events):
            if e['type'] in types: out += fn(envs[i])
        return out
    # modulators (on the grid)
    lg = subj.loss_gain
    Fi = lambda t: np.interp(t, F_t, F_g)
    # group wise driver: the effect is tied to a mix of the fatigue of the related muscle group and the global F (physics: push off - plantar flexor, lift off - hip flexor)
    if F_m is not None:
        Fgrp = {k: (1 - W_GROUP) * np.asarray(F_g) + W_GROUP * group_F(F_m, v) for k, v in GROUP_MUSCLES.items()}
    else:
        Fgrp = {k: np.asarray(F_g) for k in GROUP_MUSCLES}
    Fp = lambda t: np.interp(t, F_t, Fgrp['push'])
    Fc_ = lambda t: np.interp(t, F_t, Fgrp['clear'])
    Fq = lambda t: np.interp(t, F_t, Fgrp['quad'])
    Ftr = lambda t: np.interp(t, F_t, Fgrp['trunk'])
    def step_mul_t(t):
        m = 1 - cfgF['step_loss'] * lg * Fp(t)
        for e in events:
            w = float(event_env(e, t))
            if e['type'] == 'speed_dip': m *= 1 - 0.25 * w
            if e['type'] == 'load_carry': m *= 1 - 0.03 * w
            if e['type'] == 'speed_shift': m *= 1 - 0.10 * w
            if e['type'] == 'voluntary_slow': m *= 1 - 0.14 * w
        return m
    def cad_mul_t(t):
        m = 1 + cfgF['cad_gain'] * Fi(t)
        for e in events:
            w = float(event_env(e, t))
            if e['type'] == 'speed_dip': m *= 1 - 0.15 * w
            if e['type'] == 'speed_shift': m *= 1 - 0.07 * w
            if e['type'] == 'voluntary_slow': m *= 1 - 0.10 * w
        return m
    def limp_t(t):
        return sum(0.08 * float(event_env(e, t)) for e in events if e['type'] == 'limp')
    # --- strike timeline (right first)
    t_k = [-5.0]; X_k = [0.0]; F_k = [float(Fp(0.0))]; C_k = [float(Fc_(0.0))]; len_k = [0.0]; dt_k = [0.0]
    k = 0
    while t_k[-1] < T + 3 + 4:
        t = t_k[-1]
        Ft = float(Fi(max(t, 0)))
        cv = subj.cv_base + (cfgF['cv_end'] - 0.02) * Ft
        ell = scen.step_len * subj.speed_mul * subj.step_scale * step_mul_t(t) * (1 + cv * rng.standard_normal())
        asym = limp_t(t); ell *= (1 + asym) if (k % 2 == 0) else (1 - asym)    # limp: right step long, left short
        tau = 60.0 / (scen.cadence * subj.cadence_scale * cad_mul_t(t)) * (1 + 0.5 * cv * rng.standard_normal())
        t_k.append(t + tau); X_k.append(X_k[-1] + ell); F_k.append(float(Fp(max(t + tau, 0)))); C_k.append(float(Fc_(max(t + tau, 0)))); len_k.append(ell); dt_k.append(tau)
        k += 1
    t_k = np.array(t_k); X_k = np.array(X_k); F_k = np.array(F_k); C_k = np.array(C_k)
    # foot trajectories (right: even indexed strikes, left: odd)
    sR, hR, aR, PhiR, phR = foot_traj(t_k[0::2], X_k[0::2], F_k[0::2], tg, Ck=C_k[0::2])
    sL, hL, aL, PhiL, phL = foot_traj(t_k[1::2], X_k[1::2], F_k[1::2], tg, Ck=C_k[1::2])
    width = 0.085 * (1 + cfgF['width_gain'] * F)
    yR, yL = -width, +width
    # --- pelvis progression
    tj = t_k[:-2] + 0.3 * (t_k[2:] - t_k[:-2]); vj = X_k[:-2] + 0.114
    sp = PchipInterpolator(tj, vj)(tg)
    # lateral sway (right stance: toward the right side)
    sw = np.sin(2 * np.pi * (PhiR - 0.05))
    yp = -0.02 * sw
    psi = 3 * D2R * np.cos(2 * np.pi * PhiR)
    rho = -3 * D2R * sw
    tau_p = -0.75 * th + 1 * D2R * np.cos(4 * np.pi * PhiR)
    # --- pelvis height: soft minimum over the two feet
    def Hfoot(sf, hf, yf, side, ph):
        Lc = 0.849 * np.where(ph < 0.6, 0.995 - 0.04 * np.sin(np.pi * ph / 0.6) ** 2, 0.99)
        ds = sp - 0.056 - sf; dy = (yp + side * 0.077) - yf
        q = Lc ** 2 - ds ** 2 - dy ** 2
        return hf + np.sqrt(np.maximum(q, 1e-4)), (q < 0)
    HR, badR = Hfoot(sR, hR, yR, -1, phR); HL, badL = Hfoot(sL, hL, yL, +1, phL)
    beta = 150.0
    Hm = np.minimum(HR, HL)
    H = Hm - np.log(np.exp(-beta * (HR - Hm)) + np.exp(-beta * (HL - Hm))) / beta
    b, a = butter(2, 6.0 / (config.FS / 2))
    H = filtfilt(b, a, H) - 0.005
    hp = H + 0.0785
    # --- trunk
    lean_ev = ev_sum(['stumble'], lambda w: 6 * w) + ev_sum(['load_carry'], lambda w: 5 * w)
    lean_ev = lean_ev - ev_sum(['voluntary_slow'], lambda w: 1.0 * w)   # the trunk straightens slightly when walking slowly
    Ftr_g = np.interp(tg, F_t, Fgrp['trunk'])
    lean = scen.lean_g + cfgF['lean_add_deg'] * subj.lean_gain * Ftr_g + lean_ev        # degrees, relative to gravity
    t_pitch = (lean + np.degrees(th)) * D2R + 0.7 * D2R * np.sin(2 * np.pi * (PhiR + PhiL))
    limp_lat = ev_sum(['limp'], lambda w: 2 * w)
    t_lat = (-1.0 * sw + limp_lat) * D2R
    twist = ev_sum(['trunk_twist'], lambda w: 0.4 * w)
    t_head = -0.6 * psi + twist
    # --- arms
    arm_mul = 1 - cfgF['arm_loss'] * lg * F
    am = np.ones(N)
    for i, e in enumerate(events):
        w = envs[i]
        if e['type'] == 'stumble': am *= 1 + 0.4 * w
        if e['type'] == 'arm_hold': am *= 1 - 0.9 * w
        if e['type'] == 'load_carry': am *= 1 - 0.2 * w
        # arm swing decreases together with speed when walking slowly (non fatigue cause)
        if e['type'] == 'speed_dip': am *= 1 - 0.25 * w
        if e['type'] == 'speed_shift': am *= 1 - 0.12 * w
        if e['type'] == 'voluntary_slow': am *= 1 - 0.35 * w
        if e['type'] == 'arm_reduce': am *= 1 - 0.50 * w
    A = scen.arm_amp * arm_mul * am * subj.arm_mul
    phi_r = -A * np.cos(2 * np.pi * PhiR); phi_l = -A * np.cos(2 * np.pi * PhiL)
    elb_r = 0.3 + 0.5 * np.maximum(0, phi_r); elb_l = 0.3 + 0.5 * np.maximum(0, phi_l)
    drop = cfgF['drop_m'] * subj.drop_gain * np.interp(tg, F_t, Fgrp['quad'])
    # --- labels
    ev_cls = np.zeros(N, np.int8); ev_typ = np.zeros(N, np.int8)
    for i, e in enumerate(events):
        m = envs[i] > 0.5
        ev_cls[m] = e['cls']; ev_typ[m] = EVENT_ID[e['type']]
    fcls = np.where(F < 0.2, 0, np.where(F < 0.5, 1, 2)).astype(np.int8)
    sl = slice(PAD, N - PAD)
    vel = np.gradient(sp, 1 / config.FS)
    out = dict(t=tg, s_p=sp, y_p=yp, h_p=hp, psi=psi, rho=rho, tau=tau_p,
               t_head=t_head, t_lat=t_lat, t_pitch=t_pitch,
               phi_r=phi_r, phi_l=phi_l, elbow_r=elb_r, elbow_l=elb_l, drop=drop,
               sR=sR, yR=yR, hR=hR, aR=aR, sL=sL, yL=yL, hL=hL, aL=aL,
               PhiR=PhiR, PhiL=PhiL, F=F, fatigue_class=fcls, event_class=ev_cls, event_type=ev_typ,
               speed=vel, lean_cmd_deg=lean, arm_amp_cmd=A, unreachable=(badR | badL))
    plan = {k_: (v[sl] if isinstance(v, np.ndarray) else v) for k_, v in out.items()}
    plan['t_full'] = tg
    plan['events'] = events
    plan['strikes'] = dict(t=t_k, X=X_k, len=np.array(len_k), dt=np.array(dt_k), foot=(np.arange(len(t_k)) % 2).astype(int))
    return plan

if __name__ == '__main__':
    import sys
    scen = config.make_scenario(sys.argv[1] if len(sys.argv) > 1 else 'flat', float(sys.argv[2]) if len(sys.argv) > 2 else 3)
    T = scen.minutes * 60
    subj = config.PROFILES['ref']
    ev = make_events(T, 'default', 0)
    Ft = np.arange(int(T) + 1.0); Fg = 0.55 * Ft / T
    p = build_plan(scen, subj, T, Ft, Fg, ev, 0)
    print('events', ev)
    print('n frames', len(p['t']), 'speed mean', p['speed'].mean(), 'unreach frac', p['unreachable'].mean())
    print('h_p range', p['h_p'].min(), p['h_p'].max(), 'steps', len(p['strikes']['t']))
