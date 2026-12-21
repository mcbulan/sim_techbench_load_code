"""Data loading, node (graph) layout, normalization, and batch construction.

Input    : npz sessions produced by features.py (only the noisy IMU and sEMG features are model inputs).
Layout   : 146 column flat vector -> tensor of 6 nodes (R-arm, L-arm, R-leg, L-leg, trunk, head) (B,T,6,39).
Normalize: 'pop'   -> z score with the training set mean and std
           'calib' -> the running mean of the first K windows of the session (60 s) is subtracted (unlabelled, causal, frozen after K),
                      then divided by the training set std. This keeps the fatigue drift and removes the person specific offset.
"""
import glob
import json
import os
import numpy as np
import torch

NODE_NAMES = ['R_arm', 'L_arm', 'R_leg', 'L_leg', 'trunk', 'head']
# order in features.py: imu 13 sensors x 6 (0..77), emg 22 channels x 3 (78..143), glob 2 (144..145)
IMU_ORDER = ['head', 'torso', 'pelvis', 'humerus_r', 'humerus_l', 'forearm_r', 'forearm_l',
             'thigh_r', 'thigh_l', 'shank_r', 'shank_l', 'foot_r', 'foot_l']
N_FLAT = 13 * 6 + 22 * 3 + 2
NODE_IMU = {'R_arm': [3, 5], 'L_arm': [4, 6], 'R_leg': [7, 9, 11], 'L_leg': [8, 10, 12], 'trunk': [1, 2], 'head': [0]}
NODE_EMG = {'R_arm': [7, 8, 9], 'L_arm': [18, 19, 20], 'R_leg': list(range(0, 7)), 'L_leg': list(range(11, 18)),
            'trunk': [10, 21], 'head': []}
NODE_GLOB = {'trunk': [0, 1]}
NODE_DIM = 39

# anatomical adjacency for legs, arms, and trunk (with self loops, undirected)
ADJ_EDGES = [('trunk', 'R_arm'), ('trunk', 'L_arm'), ('trunk', 'R_leg'), ('trunk', 'L_leg'), ('trunk', 'head'),
             ('R_arm', 'L_leg'), ('L_arm', 'R_leg'), ('R_arm', 'L_arm'), ('R_leg', 'L_leg')]


def adjacency():
    a = np.eye(6, dtype=np.float32)
    for u, v in ADJ_EDGES:
        i, j = NODE_NAMES.index(u), NODE_NAMES.index(v)
        a[i, j] = a[j, i] = 1.0
    return a


def node_index():
    """(6, 39) gather index, empty slots are filled with N_FLAT (zero column)."""
    idx = np.full((6, NODE_DIM), N_FLAT, dtype=np.int64)
    for n, name in enumerate(NODE_NAMES):
        cols = []
        for s in NODE_IMU[name]:
            cols += [s * 6 + f for f in range(6)]
        for c in NODE_EMG[name]:
            cols += [78 + c * 3 + f for f in range(3)]
        for g in NODE_GLOB.get(name, []):
            cols.append(144 + g)
        idx[n, :len(cols)] = cols
    return idx


def modality_mask(mode):
    """mode: both | imu | emg -> (146,) 0/1 mask."""
    m = np.ones(N_FLAT, dtype=np.float32)
    if mode == 'imu':
        m[78:144] = 0.0
    elif mode == 'emg':
        m[0:78] = 0.0
        m[144:] = 0.0
    return m


class Session:
    """Single session: raw features and labels."""

    def __init__(self, path):
        d = np.load(path, allow_pickle=True)
        self.path = path
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.subject = int(self.name[1:4])
        self.scenario = self.name[5:]
        nw = d['imu'].shape[0]
        self.x = np.concatenate([d['imu'].reshape(nw, -1), d['emg'].reshape(nw, -1), d['glob']], 1).astype(np.float32)
        assert self.x.shape[1] == N_FLAT
        self.F = d['F'].astype(np.float32)
        self.F_fore = d['F_fore'].astype(np.float32)
        self.fore_mask = d['fore_mask'].astype(np.float32)
        self.fat_state = d['fat_state'].astype(np.float32)
        self.cause = d['cause'].astype(np.int64)
        self.evtype = d['evtype'].astype(np.int64)
        self.t_end = d['t_end'].astype(np.float32)
        self.pose = d['pose'].astype(np.float32)
        self.pmask = d['pmask'].astype(np.float32)
        self.onset_t = float(d['onset_t'])
        self.attrs = json.loads(str(d['attrs']))
        self.fatigue_off = bool(self.attrs.get('fatigue_off', 0))
        self.grade = float(self.attrs.get('grade', 0.0))
        self.nw = nw


def load_sessions(folder):
    files = sorted(glob.glob(os.path.join(folder, '*.npz')))
    return [Session(f) for f in files]


def calib_subtract(x, k=24):
    """Causal running mean (first k windows), then frozen. x: (T, D)."""
    cs = np.cumsum(x, 0) / np.arange(1, len(x) + 1)[:, None]
    ref = cs.copy()
    if len(x) > k:
        ref[k:] = cs[k - 1]
    return x - ref


class Normalizer:
    def __init__(self, mode='pop', calib_k=24):
        self.mode, self.k = mode, calib_k
        self.mu = None
        self.sd = None
        self.pmu = None
        self.psd = None

    def _pre(self, s):
        return calib_subtract(s.x, self.k) if self.mode == 'calib' else s.x

    def fit(self, sessions):
        X = np.concatenate([self._pre(s) for s in sessions], 0)
        self.mu = X.mean(0) if self.mode == 'pop' else np.zeros(X.shape[1], np.float32)
        self.sd = X.std(0) + 1e-6
        P = np.concatenate([s.pose for s in sessions], 0)
        M = np.concatenate([s.pmask for s in sessions], 0)
        w = M.sum(0) + 1e-6
        self.pmu = (P * M).sum(0) / w
        self.psd = np.sqrt((((P - self.pmu) ** 2) * M).sum(0) / w) + 1e-6
        return self

    def transform(self, s):
        x = (self._pre(s) - self.mu) / self.sd
        return np.clip(x, -8, 8).astype(np.float32)

    def pose(self, s):
        return ((s.pose - self.pmu) / self.psd * s.pmask).astype(np.float32)


class Item:
    """Normalized session (tensor)."""

    def __init__(self, s, norm):
        self.s = s
        self.x = torch.from_numpy(norm.transform(s))
        self.pose = torch.from_numpy(norm.pose(s))
        self.pmask = torch.from_numpy(s.pmask)
        self.F = torch.from_numpy(s.F)
        self.Ff = torch.from_numpy(s.F_fore)
        self.fm = torch.from_numpy(s.fore_mask)
        self.fat = torch.from_numpy(s.fat_state)
        self.cause = torch.from_numpy(s.cause)


def collate(items, crop=None, rng=None, noise=0.0, drop=0.0):
    """Fill empty slots with zeros. crop=(min_len) -> random start/end cropping (training augmentation)."""
    seqs = []
    for it in items:
        T = it.x.shape[0]
        a, b = 0, T
        if crop is not None and rng is not None and T > crop:
            L = int(rng.integers(crop, T + 1))
            a = int(rng.integers(0, T - L + 1))
            b = a + L
        seqs.append((it, a, b))
    Tm = max(b - a for _, a, b in seqs)
    B = len(seqs)
    x = torch.zeros(B, Tm, N_FLAT)
    pose = torch.zeros(B, Tm, 6, 3)
    pm = torch.zeros(B, Tm, 6, 3)
    F = torch.zeros(B, Tm)
    Ff = torch.zeros(B, Tm)
    fm = torch.zeros(B, Tm)
    fat = torch.zeros(B, Tm)
    cause = torch.zeros(B, Tm, dtype=torch.long)
    valid = torch.zeros(B, Tm)
    for i, (it, a, b) in enumerate(seqs):
        L = b - a
        x[i, :L] = it.x[a:b]
        pose[i, :L] = it.pose[a:b]
        pm[i, :L] = it.pmask[a:b]
        F[i, :L], Ff[i, :L], fm[i, :L] = it.F[a:b], it.Ff[a:b], it.fm[a:b]
        fat[i, :L], cause[i, :L] = it.fat[a:b], it.cause[a:b]
        valid[i, :L] = 1.0
    if noise > 0:
        x = x + noise * torch.randn_like(x) * valid[..., None]
    if drop > 0:
        x = x * (torch.rand(B, 1, N_FLAT) > drop).float()
    return dict(x=x, pose=pose, pmask=pm, F=F, Ff=Ff, fm=fm, fat=fat, cause=cause, valid=valid)


def to_nodes(x, idx, mod_mask):
    """x (B,T,146) -> (B,T,6,39). idx (6,39) LongTensor. mod_mask (146,) tensor."""
    x = x * mod_mask
    xp = torch.cat([x, torch.zeros(*x.shape[:-1], 1, dtype=x.dtype)], -1)
    return xp[..., idx]
