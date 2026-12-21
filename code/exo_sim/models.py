"""Fatigue detection models: GraphMamba (proposed) and baseline models with the same heads.

All models are causal (they do not see future windows), so they can run in real time (streaming) with the same weights.
Shared output heads (for each window):
  fat   : fatigue state logit (F >= 0.2)
  F     : hidden fatigue level 0-1 (sigmoid)
  Ff    : fatigue forecast 60 s ahead, 0-1 (sigmoid)
  cause : 3 class logit (0 no event, 1 transient event, 2 permanent behaviour change)
  pose  : (6,3) limb posture auxiliary target (z score)
The Mamba block is written as a pure PyTorch selective SSM (Gu & Dao 2023), runs on CPU, and supports the streaming mode.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from data import adjacency, node_index, N_FLAT, NODE_DIM


# ------------------------------------------------------------------ Mamba block
class MambaBlock(nn.Module):
    """Selective state space block. x: (B,T,d). state: (conv_buf (B,Di,k-1), h (B,Di,N))."""

    def __init__(self, d_model, d_state=16, expand=2, d_conv=4):
        super().__init__()
        self.di = expand * d_model
        self.n = d_state
        self.k = d_conv
        self.dt_rank = max(4, math.ceil(d_model / 16))
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * self.di, bias=False)
        self.conv = nn.Conv1d(self.di, self.di, d_conv, groups=self.di, bias=True)
        self.x_proj = nn.Linear(self.di, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.di, bias=True)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.di, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.di))
        self.out_proj = nn.Linear(self.di, d_model, bias=False)
        # dt initialization in the range 1e-3 .. 1e-1 (log uniform)
        dt = torch.exp(torch.rand(self.di) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x, state=None):
        B, T, _ = x.shape
        u = self.norm(x)
        xz = self.in_proj(u)
        xi, z = xz.chunk(2, -1)                       # (B,T,Di)
        xi = xi.transpose(1, 2)                       # (B,Di,T)
        if state is None:
            buf = xi.new_zeros(B, self.di, self.k - 1)
            h = xi.new_zeros(B, self.di, self.n)
        else:
            buf, h = state
        xc = torch.cat([buf, xi], 2)
        new_buf = xc[:, :, -(self.k - 1):]
        xi = Fn.silu(self.conv(xc))                   # (B,Di,T) causal (left padding with buf)
        xi = xi.transpose(1, 2)                       # (B,T,Di)
        dbc = self.x_proj(xi)
        dt, Bm, Cm = dbc.split([self.dt_rank, self.n, self.n], -1)
        dt = Fn.softplus(self.dt_proj(dt))            # (B,T,Di)
        A = -torch.exp(self.A_log)                    # (Di,N)
        dA = torch.exp(dt.unsqueeze(-1) * A)          # (B,T,Di,N)
        dBu = dt.unsqueeze(-1) * Bm.unsqueeze(2) * xi.unsqueeze(-1)
        ys = []
        for t in range(T):
            h = dA[:, t] * h + dBu[:, t]
            ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1))
        y = torch.stack(ys, 1) + xi * self.D
        y = y * Fn.silu(z)
        return x + self.out_proj(y), (new_buf, h)


class MambaStack(nn.Module):
    def __init__(self, d_model, n_layers=2, d_state=16, expand=2):
        super().__init__()
        self.layers = nn.ModuleList([MambaBlock(d_model, d_state, expand) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, states=None):
        new = []
        for i, l in enumerate(self.layers):
            x, s = l(x, None if states is None else states[i])
            new.append(s)
        return self.norm(x), new


# ------------------------------------------------------------------ shared heads
class Heads(nn.Module):
    def __init__(self, d, pose_from_nodes=False, d_node=0):
        super().__init__()
        self.pose_from_nodes = pose_from_nodes
        self.trunk = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.fat = nn.Linear(d, 1)
        self.F = nn.Linear(d, 1)
        self.Ff = nn.Linear(d, 1)
        self.cause = nn.Linear(d, 3)
        self.pose = nn.Linear(d_node, 3) if pose_from_nodes else nn.Linear(d, 18)

    def forward(self, h, node_emb=None):
        z = self.trunk(h)
        out = dict(fat=self.fat(z).squeeze(-1), F=torch.sigmoid(self.F(z)).squeeze(-1),
                   Ff=torch.sigmoid(self.Ff(z)).squeeze(-1), cause=self.cause(z))
        if self.pose_from_nodes:
            out['pose'] = self.pose(node_emb)            # (B,T,6,3)
        else:
            out['pose'] = self.pose(h).view(*h.shape[:2], 6, 3)
        return out


# ------------------------------------------------------------------ GraphMamba
class GraphAttn(nn.Module):
    """Single head graph attention layer (GAT) on a fixed anatomical adjacency."""

    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.register_buffer('mask', torch.from_numpy(adjacency()) > 0)

    def forward(self, h):                              # (B,T,6,d)
        q, k, v = self.q(h), self.k(h), self.v(h)
        a = torch.einsum('btnd,btmd->btnm', q, k) / math.sqrt(h.shape[-1])
        a = a.masked_fill(~self.mask, -1e9).softmax(-1)
        return self.norm(h + self.o(torch.einsum('btnm,btmd->btnd', a, v)))


class GraphMamba(nn.Module):
    """Node specific encoder -> 2 GAT layers (limb graph) -> fusion -> Mamba -> heads."""
    name = 'GraphMamba'
    uses_nodes = True

    def __init__(self, d_node=32, d_model=64, n_layers=2, n_gat=2, d_state=16):
        super().__init__()
        self.W = nn.Parameter(torch.randn(6, NODE_DIM, d_node) / math.sqrt(NODE_DIM))
        self.b = nn.Parameter(torch.zeros(6, d_node))
        self.node_emb = nn.Parameter(torch.randn(6, d_node) * 0.1)
        self.enc_norm = nn.LayerNorm(d_node)
        self.gat = nn.ModuleList([GraphAttn(d_node) for _ in range(n_gat)])
        self.merge = nn.Sequential(nn.Linear(6 * d_node, d_model), nn.GELU())
        self.mamba = MambaStack(d_model, n_layers, d_state)
        self.heads = Heads(d_model, pose_from_nodes=True, d_node=d_node)

    def forward(self, xn, states=None):               # xn (B,T,6,39)
        h = torch.einsum('btnf,nfd->btnd', xn, self.W) + self.b + self.node_emb
        h = Fn.gelu(self.enc_norm(h))
        for g in self.gat:
            h = g(h)
        z = self.merge(h.flatten(2))
        z, st = self.mamba(z, states)
        out = self.heads(z, h)
        return out, st


# ------------------------------------------------------------------ baseline models (flat 146 input)
class MambaOnly(nn.Module):
    name = 'MambaOnly'
    uses_nodes = False

    def __init__(self, d_model=72, n_layers=2, d_state=16):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(N_FLAT, d_model), nn.GELU())
        self.mamba = MambaStack(d_model, n_layers, d_state)
        self.heads = Heads(d_model)

    def forward(self, x, states=None):
        z, st = self.mamba(self.inp(x), states)
        return self.heads(z), st


class CausalConv(nn.Module):
    def __init__(self, d, k, dil):
        super().__init__()
        self.pad = (k - 1) * dil
        self.c1 = nn.Conv1d(d, d, k, dilation=dil)
        self.c2 = nn.Conv1d(d, d, k, dilation=dil)
        self.bn1 = nn.BatchNorm1d(d)
        self.bn2 = nn.BatchNorm1d(d)

    def forward(self, x, valid):                       # x (B,d,T)
        h = Fn.gelu(self.bn1(self.c1(Fn.pad(x, (self.pad, 0)))))
        h = self.bn2(self.c2(Fn.pad(h, (self.pad, 0))))
        return Fn.gelu(x + h)


def alibi_bias(T, heads, device):
    """Relative distance (ALiBi) bias for causal attention: it carries no absolute time information."""
    slopes = torch.tensor([2 ** (-(i + 1) * 4.0 / heads) for i in range(heads)], device=device)
    i = torch.arange(T, device=device)
    dist = (i[:, None] - i[None, :]).clamp(min=0).float()
    bias = -slopes[:, None, None] * dist
    causal = torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), 1)
    return bias.masked_fill(causal, float('-inf'))


class CausalAttn(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):                              # (B,T,d)
        B, T, d = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = q @ k.transpose(-1, -2) / math.sqrt(d // self.h) + alibi_bias(T, self.h, x.device)
        y = (a.softmax(-1) @ v).transpose(1, 2).reshape(B, T, d)
        return self.norm(x + self.o(y))


class TCNAttn(nn.Module):
    name = 'TCN_Attn'
    uses_nodes = False

    def __init__(self, d_model=60, dil=(1, 2, 4)):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(N_FLAT, d_model), nn.GELU())
        self.tcn = nn.ModuleList([CausalConv(d_model, 3, d) for d in dil])
        self.attn = CausalAttn(d_model)
        self.heads = Heads(d_model)

    def forward(self, x, states=None):
        h = self.inp(x).transpose(1, 2)
        for l in self.tcn:
            h = l(h, None)
        return self.heads(self.attn(h.transpose(1, 2))), None


class LSTMNet(nn.Module):
    name = 'LSTM'
    uses_nodes = False

    def __init__(self, d_model=72, n_layers=2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(N_FLAT, d_model), nn.GELU())
        self.rnn = nn.LSTM(d_model, d_model, n_layers, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.heads = Heads(d_model)

    def forward(self, x, states=None):
        h, st = self.rnn(self.inp(x), states)
        return self.heads(self.norm(h)), st


class TransformerNet(nn.Module):
    name = 'Transformer'
    uses_nodes = False

    def __init__(self, d_model=72, n_layers=2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(N_FLAT, d_model), nn.GELU())
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(nn.ModuleDict(dict(attn=CausalAttn(d_model), ff=nn.Sequential(
                nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model)), n=nn.LayerNorm(d_model))))
        self.heads = Heads(d_model)

    def forward(self, x, states=None):
        h = self.inp(x)
        for b in self.blocks:
            h = b['attn'](h)
            h = b['n'](h + b['ff'](h))
        return self.heads(h), None


REGISTRY = {'GraphMamba': GraphMamba, 'MambaOnly': MambaOnly, 'TCN_Attn': TCNAttn, 'LSTM': LSTMNet,
            'Transformer': TransformerNet}


def build(name, **kw):
    return REGISTRY[name](**kw)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == '__main__':
    # unit test: shape, causality, and streaming mode equivalence
    torch.manual_seed(0)
    idx = torch.from_numpy(node_index())
    for name in REGISTRY:
        m = build(name).eval()
        x = torch.randn(2, 30, N_FLAT)
        inp = x if not m.uses_nodes else x[..., idx.clamp(max=N_FLAT - 1)]
        with torch.no_grad():
            o, _ = m(inp)
            x2 = x.clone()
            x2[:, 20:] += 5.0
            inp2 = x2 if not m.uses_nodes else x2[..., idx.clamp(max=N_FLAT - 1)]
            o2, _ = m(inp2)
        causal = torch.allclose(o['fat'][:, :20], o2['fat'][:, :20], atol=1e-5)
        line = f"{name:12s} param={n_params(m):7d} fat{tuple(o['fat'].shape)} pose{tuple(o['pose'].shape)} causal={causal}"
        if name in ('GraphMamba', 'MambaOnly', 'LSTM'):
            st, outs = None, []
            with torch.no_grad():
                for t in range(30):
                    ot, st = m(inp[:, t:t + 1], st)
                    outs.append(ot['fat'])
            line += f" stream_diff={float((torch.cat(outs, 1) - o['fat']).abs().max()):.2e}"
        print(line)
