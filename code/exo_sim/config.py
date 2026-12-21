"""General settings, subject profiles, and walking and fatigue parameters.
All numerical 'fatigue effect' values are ASSUMPTIONS (inspired by literature trends) and
adjustable. They must be reported as assumptions in the paper."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import warnings
warnings.filterwarnings('ignore')
from dataclasses import dataclass, field
import numpy as np

FS = 100.0            # logging frequency (Hz) for kinematics and IMU
FS_EMG = 1000.0       # sEMG sampling frequency (Hz)
MODEL_MASS_REF = 84.26
MODEL_NAME = 'myofullbody'
G = 9.81

# Time compression factor (kappa): a 1 s step is given to CumulativeFatigue as kappa seconds.
# Tuned with calibrate_kappa so that F_final is about 0.55 on the flat 30 min reference.
KAPPA_DEFAULT = 0.45

@dataclass
class Subject:
    name: str = 'ref'
    age: int = 35
    height: float = 1.75
    mass: float = 80.0
    sex: str = 'M'
    speed_mul: float = 1.0
    arm_mul: float = 1.0
    cv_base: float = 0.02
    fat_mul: float = 1.0          # fatigue rate multiplier (random across subjects)
    strength_mul: float = 1.0     # muscle strength multiplier: the same task relative load scales with 1/strength_mul
    leg_len_mul: float = 1.0      # height independent leg length multiplier: step length ~ L, cadence ~ L^-0.5 (inverted pendulum scaling)
    rec_mul: float = 1.0          # between subject difference in the 3CC-r recovery multiplier r

    @property
    def bmi(self): return self.mass / self.height ** 2
    @property
    def height_z(self): return (self.height - 1.75) / 0.10
    @property
    def bmi_z(self): return (self.bmi - 26.1) / 5.0
    @property
    def lean_gain(self): return float(np.clip(1 + 0.6 * self.height_z - 0.5 * self.bmi_z, 0.4, 1.8))
    @property
    def drop_gain(self): return float(np.clip(1 - 0.7 * self.height_z + 0.8 * self.bmi_z, 0.3, 2.0))
    @property
    def loss_gain(self): return float(np.clip(1 - 0.4 * self.height_z + 0.5 * self.bmi_z, 0.5, 1.8))
    @property
    def fatigability(self): return float(np.clip((1 + 0.3 * self.bmi_z) * self.fat_mul, 0.4, 2.2))
    @property
    def step_scale(self):
        # The model legs are not scaled, so the height effect is kept limited
        return (1 + 0.5 * (self.height / 1.75 - 1)) * self.leg_len_mul
    @property
    def cadence_scale(self): return self.leg_len_mul ** -0.5

PROFILES = {
    'ref': Subject('ref', 35, 1.75, 80.0),
    'tall_lean': Subject('tall_lean', 30, 1.90, 70.0),
    'short_heavy': Subject('short_heavy', 45, 1.62, 95.0),
    'young_athletic': Subject('young_athletic', 24, 1.80, 75.0),
    'older': Subject('older', 68, 1.70, 70.0, speed_mul=0.92, arm_mul=0.8, cv_base=0.03),
}

@dataclass
class Scenario:
    name: str = 'flat'
    grade: float = 0.0           # 0.07 = 7 percent grade
    minutes: float = 30.0
    step_len: float = 0.64       # m (short because the model is small)
    cadence: float = 112.0       # steps/min
    lean_g: float = 4.0          # degrees, forward trunk lean relative to gravity (fresh)
    arm_amp: float = 0.32        # rad
    incline_factor: dict = field(default_factory=dict)

    @property
    def theta(self): return float(np.arctan(self.grade))

def make_scenario(kind, minutes=None, grade=0.07):
    if kind == 'flat':
        return Scenario('flat', 0.0, minutes or 30.0, 0.64, 112.0, 4.0, 0.32)
    if kind == 'uphill':
        return Scenario('uphill', grade, minutes or 10.0, 0.56, 108.0, 9.0, 0.30, dict(INCLINE_FACTOR))
    raise ValueError(kind)

# Fatigue effects (for F=1). Assumption.
FATIGUE = dict(step_loss=0.12, cad_gain=0.04, arm_loss=0.40, lean_add_deg=8.0, drop_m=0.025,
               cv_end=0.04, clear_loss=0.25, width_gain=0.10, toe_loss=0.20)

# Muscle activation multipliers on a slope
INCLINE_FACTOR = dict(glmax1=1.8, vaslat=1.6, soleus=1.3, recfem=1.2, bflh=1.3, gaslat=1.3, LTpL_L3=1.4)

# sEMG channels: (name, side dependent or not, type)
EMG_MUSCLES = ['glmax1', 'vaslat', 'recfem', 'bflh', 'gaslat', 'soleus', 'tibant', 'DELT2', 'BIClong', 'TRIlong', 'LTpL_L3']
# gait phase Gaussian bursts: (peak, width, amplitude)
EMG_BURSTS = {
    'glmax1': [(0.05, 0.06, 0.35)], 'vaslat': [(0.10, 0.08, 0.30)], 'recfem': [(0.05, 0.07, 0.15), (0.62, 0.06, 0.18)],
    'bflh': [(0.92, 0.07, 0.30), (0.05, 0.05, 0.12)], 'gaslat': [(0.30, 0.09, 0.30)], 'soleus': [(0.30, 0.10, 0.45)],
    'tibant': [(0.02, 0.05, 0.30), (0.75, 0.10, 0.25)],
    'DELT2': [(0.0, 0.12, 0.12)], 'BIClong': [(0.5, 0.12, 0.08)], 'TRIlong': [(0.0, 0.12, 0.08)],
    'LTpL_L3': [(0.0, 0.07, 0.18), (0.5, 0.07, 0.18)],
}
IMU_BODIES = {   # sensor name -> (body, preferred local position)
    'head': 'head', 'torso': 'torso', 'pelvis': 'sacrum',
    'humerus_r': 'humerus_r', 'humerus_l': 'humerus_l', 'forearm_r': 'radius_r', 'forearm_l': 'radius_l',
    'thigh_r': 'femur_r', 'thigh_l': 'femur_l', 'shank_r': 'tibia_r', 'shank_l': 'tibia_l',
    'foot_r': 'calcn_r', 'foot_l': 'calcn_l',
}


# sEMG fatigue template coefficients (can be randomized)
EMG_FATIGUE = dict(rms_gain=0.8, mdf_shift=0.28)
FATIGUE_DEFAULT = dict(FATIGUE)
EMG_FATIGUE_DEFAULT = dict(EMG_FATIGUE)

def random_subject(seed):
    """Random subject (height, weight, age, speed, arm swing, step variability, fatigue rate)."""
    r = np.random.default_rng(10_000 + seed)
    h = float(np.clip(r.normal(1.74, 0.08), 1.55, 1.95))
    bmi = float(np.clip(r.normal(25.0, 3.5), 19, 34))
    age = int(r.integers(20, 66))
    spd = float(np.clip(1.0 - 0.002 * (age - 35) + r.normal(0, 0.04), 0.82, 1.12))
    arm = float(np.clip(r.normal(1.0, 0.12) - 0.003 * max(age - 35, 0), 0.6, 1.3))
    # v5: strength, leg length and recovery multipliers (new random stream, does not disturb the old fields)
    r2 = np.random.default_rng(40_000 + seed)
    stre = float(np.clip(r2.lognormal(0.0, 0.12) * (1 - 0.004 * max(age - 40, 0)), 0.7, 1.3))
    legl = float(np.clip(r2.normal(1.0, 0.03), 0.92, 1.08))
    recm = float(np.clip(r2.lognormal(0.0, 0.25), 0.5, 2.0))
    return Subject(f'S{seed:03d}', age, round(h, 3), round(bmi * h * h, 1), 'M', spd, arm,
                   float(r.uniform(0.015, 0.035)), float(r.uniform(0.7, 1.4)), strength_mul=stre, leg_len_mul=legl, rec_mul=recm)

def randomize_effects(seed, exclude=(), scale=1.0):
    """v5: samples from the sourced range table (effects.py) and also samples the sign for effects with uncertain sign."""
    import effects
    return effects.sample_effects(seed, exclude, scale)
