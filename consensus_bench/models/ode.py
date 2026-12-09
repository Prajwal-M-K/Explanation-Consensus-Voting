"""Sequence member 'neural_ode': an ODE-RNN discrete-time hazard model.

The steps of every cohort are irregularly spaced. A GRU or a transformer sees the gaps only as an
extra input channel; an ODE-RNN lets the hidden state evolve continuously through each gap along a
learned vector field, then updates it with the new observation (Rubanova et al., 2019, "Latent
ODEs for irregularly-sampled time series").

    per unit and step   x = [F features, unit type embedding (2), unit identity (8)] -> Linear -> 32
    per unit            h_0 = 0; for each real step t:
                            h <- ODESolve(f, h, over the gap delta_t[t])     (t > 0)
                            h <- GRUCell(x_t, h)
    units               LayerNorm, per-unit projection to 8 numbers, concatenated over the units
    fused with Linear(globals) -> MLP trunk (64) -> hazard logits [B, K]

Solver: fixed-step RK4 on a normalised time s in [0, 1] with dh/ds = gap * f(h), so every sequence
in the batch integrates over its own gap in one vectorised solve. Gradients flow by ordinary
backpropagation through the solver steps, so no adjoint method is needed and the model is
deterministic. Padded steps (t >= visit_length) leave the state untouched.
"""

from typing import Sequence

import torch
import torch.nn as nn


class ODEFunc(nn.Module):
    """Autonomous vector field f(h); tanh keeps it bounded for stable integration."""

    def __init__(self, d: int, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, width), nn.Tanh(), nn.Linear(width, d), nn.Tanh())

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


def rk4_solve(func: nn.Module, h: torch.Tensor, gap: torch.Tensor, n_steps: int) -> torch.Tensor:
    """Integrate dh/dt = f(h) over a per-row duration `gap` [M] with fixed-step RK4."""
    g = gap.unsqueeze(-1)
    ds = 1.0 / n_steps
    for _ in range(n_steps):
        k1 = g * func(h)
        k2 = g * func(h + 0.5 * ds * k1)
        k3 = g * func(h + 0.5 * ds * k2)
        k4 = g * func(h + ds * k3)
        h = h + (ds / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return h


class ODEHazardNet(nn.Module):
    """ODE-RNN over each unit's trajectory -> discrete-time hazard logits [B, num_bins]."""

    def __init__(self, num_global: int, node_feats: int, num_bins: int, max_gap: float,
                 node_types: Sequence[int], num_node_types: int, unit_embedding_dim: int = 8,
                 unit_readout_dim: int = 8, d_hidden: int = 32, d_out: int = 64, n_steps: int = 4,
                 dropout: float = 0.1):
        """max_gap: gap clamp in delta_t units (the cohort layout's max_gap)."""
        super().__init__()
        self.n_steps = n_steps
        self.max_gap = max_gap
        self.d_hidden = d_hidden
        types = torch.tensor([int(t) for t in node_types], dtype=torch.long)
        # Parameters are created in this order so that a given seed gives the same initial weights.
        self.register_buffer('node_types', types)
        self.type_emb = nn.Embedding(num_node_types, 2)
        self.unit_emb = nn.Embedding(len(types), unit_embedding_dim)
        self.inp = nn.Linear(node_feats + 2 + unit_embedding_dim, d_hidden)
        self.odefunc = ODEFunc(d_hidden)
        self.cell = nn.GRUCell(d_hidden, d_hidden)
        self.norm = nn.LayerNorm(d_hidden)
        self.region_proj = nn.Linear(d_hidden, unit_readout_dim)
        self.global_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(num_global, d_out))
        self.trunk = nn.Sequential(nn.Linear(len(types) * unit_readout_dim + d_out, 64), nn.ReLU(),
                                   nn.Dropout(dropout))
        self.hazard_head = nn.Linear(64, num_bins)
        nn.init.constant_(self.hazard_head.bias, -2.2)       # ~10% baseline hazard per bin

    def forward(self, node_features, global_features, delta_t, visit_lengths):
        B, N, T, _ = node_features.shape
        parts = [node_features, self.type_emb(self.node_types)[None, :, None, :].expand(B, N, T, 2),
                 self.unit_emb.weight[None, :, None, :].expand(B, N, T, -1)]
        x = self.inp(torch.cat(parts, dim=-1)).reshape(B * N, T, self.d_hidden)
        gaps = delta_t.clamp(min=0.0, max=self.max_gap).repeat_interleave(N, dim=0)   # [B*N, T]
        lengths = visit_lengths.repeat_interleave(N)                                  # [B*N]
        h = x.new_zeros(B * N, self.d_hidden)
        for t in range(T):
            active = (t < lengths).unsqueeze(-1)
            if t > 0:
                h = torch.where(active, rk4_solve(self.odefunc, h, gaps[:, t], self.n_steps), h)
            h = torch.where(active, self.cell(x[:, t], h), h)
        units = self.region_proj(self.norm(h).view(B, N, self.d_hidden)).reshape(B, -1)
        fused = torch.cat([units, self.global_proj(global_features)], dim=-1)
        return self.hazard_head(self.trunk(fused))
