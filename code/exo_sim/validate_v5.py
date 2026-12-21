"""v5 validation figures (black and white, English labels, for the paper).
Figure 1: recovery parameter sweep and the chosen value. Figure 2: sourced effect ranges and the distribution of example values.
Usage: python validate_v5.py  (output val/figs_v5/*.png)

"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import config, fatigue_model, effects

os.makedirs('val/figs_v5', exist_ok=True)
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.linewidth': 0.6})


def fig1():
    MJB = 'val/A_none/_model/model.mjb'
    sc = config.make_scenario('flat', 30); sc.incline_factor = {}
    ref = config.PROFILES['ref']; kap = config.KAPPA_DEFAULT
    T = 1800.0; rest = 900.0
    sw = json.load(open('val/recovery_sweep.json'))
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
    styles = {0.2: (':', 0.8), 0.6: ('-', 1.6), 1.0: ('--', 0.9)}
    for rm, (ls, lw) in styles.items():
        t, Fg, Fm, Ffull = fatigue_model.compute_fatigue(MJB, sc, ref, T, None, kap, 0, rec_mul=rm, rest=(T, rest), full=True)
        tm = np.arange(len(Ffull)) / 60.0
        ax[0].plot(tm, Ffull, 'k', ls=ls, lw=lw, label=f'r multiplier {rm}')
    ax[0].axvline(30, color='gray', lw=0.5); ax[0].text(29.3, 0.05, 'rest starts', fontsize=7, rotation=90, va='bottom', ha='right')
    ax[0].set_xlabel('real time (min)'); ax[0].set_ylabel('global fatigue index F'); ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title('(a) 30 min walk followed by 15 min rest', fontsize=8)
    rms = sorted(float(k) for k in sw)
    ax[1].axhspan(2.0, 4.0, color='0.85', label='cited range 2-4 min')
    ax[1].plot(rms, [sw[str(k)]['t_1_over_e_min'] for k in rms], 'k-o', ms=3, lw=0.8, label='1/e recovery time')
    ax[1].plot(rms, [sw[str(k)]['t_half_min'] for k in rms], 'k--s', ms=3, lw=0.8, mfc='white', label='half recovery time')
    ax[1].axvline(0.6, color='k', lw=0.5, ls=':'); ax[1].text(0.63, 5.2, 'chosen 0.6', fontsize=7)
    ax[1].set_xlabel('recovery rate multiplier'); ax[1].set_ylabel('time (min)'); ax[1].legend(frameon=False, fontsize=7, loc='upper center')
    ax[1].set_title('(b) recovery time versus multiplier', fontsize=8)
    for a in ax: a.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig('val/figs_v5/fig1_recovery_sweep.png', dpi=300); plt.close(fig)


def fig2():
    E = effects.EFFECTS
    names = list(E)
    # example values: attrs of the matrix D_high sessions (effect sample)
    samp = {k: [] for k in names}
    for f in sorted(glob.glob('data/v5_matrix/D_high/npz/*.npz')):
        d = np.load(f, allow_pickle=True); at = json.loads(str(d['attrs']))
        ef = at.get('effects')
        if isinstance(ef, str): ef = json.loads(ef)
        if isinstance(ef, list): ef = dict(ef)
        if not ef: continue
        for k in names:
            if k in ef: samp[k].append(float(ef[k]))
    # normalized range bars
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    for i, k in enumerate(names):
        v = E[k]; lo, hi, pp, nom, ev = v[2], v[3], v[4], v[5], v[6]
        scale = hi
        two = pp is not None
        a, b = (-hi, hi) if two else (lo, hi)
        ax.plot([a / scale, b / scale], [i, i], lw=0.6, color='0.6')
        ax.plot([lo / scale, hi / scale], [i, i], lw=4, color='0.6', solid_capstyle='butt')
        if two: ax.plot([-hi / scale, -lo / scale], [i, i], lw=4, color='0.6', solid_capstyle='butt')
        ax.plot([nom / scale], [i], 'k|', ms=9)
        sv = np.array(samp[k]) / scale
        if len(sv): ax.plot(sv, np.full(len(sv), i) + 0.0, 'ko', ms=3, mfc='white')
        ax.text(1.12, i, ev, fontsize=7, va='center')
    ax.set_yticks(range(len(names)))
    labels = {'step_loss': 'step length change', 'cad_gain': 'cadence change', 'cv_end': 'step variability', 'width_gain': 'step width change',
              'lean_add_deg': 'trunk lean added', 'arm_loss': 'arm swing loss', 'drop_m': 'thigh/foot drop', 'clear_loss': 'foot clearance change',
              'toe_loss': 'push-off loss', 'mdf_shift': 'median frequency drop', 'rms_gain': 'sEMG RMS gain'}
    ax.set_yticklabels([f"{labels[k]} ({E[k][1]})" for k in names]); ax.invert_yaxis()
    ax.axvline(0, color='k', lw=0.4)
    ax.set_xlabel('effect at F = 1 divided by upper bound', fontsize=8)
    ax.set_xlim(-1.15, 1.2)
    ax.text(1.12, -0.9, 'evidence', fontsize=7)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig('val/figs_v5/fig2_effect_ranges.png', dpi=300); plt.close(fig)


if __name__ == '__main__':
    import sys
    which = sys.argv[1:] or ['1', '2']
    if '1' in which: fig1()
    if '2' in which: fig2()
    print('done')
