"""Sequence members 'mamba' and 'transformer': a per-unit temporal encoder, then a graph-attention
layer over the units, then fusion with the index-time globals (Time-then-Graph).

The graph layer receives only self-loop edges (no message passing between units), so every unit's
trajectory is encoded independently; the layer then acts as a per-unit attention-weighted
transform with a residual connection and layer normalisation.

    input  [B, U, T, F]  + unit type embedding (2) + gap encoding (2) + unit identity (8)
    -> Linear -> 32 -> temporal encoder (selective state space or causal transformer) per unit
    -> last real step -> Linear -> 128 -> LayerNorm
    -> graph attention (4 heads, 64) with self-loops
    -> per-unit projection to 8 numbers, concatenated over the units
    -> concatenated with Linear(globals) -> MLP trunk (64) -> hazard logits [B, K]

All modules are written in plain PyTorch. The model also carries a regression head and a
classification head that the survival task does not use: they are created so that the random
initialisation of the other weights (and the parameter set of saved checkpoints) stays the same.
"""

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Temporal encoders: [B, T, D] -> [B, T, D]
# ---------------------------------------------------------------------------
class MambaLayer(nn.Module):
    """Selective state-space layer (Mamba) with a sequential scan."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 dt_min: float = 0.001, dt_max: float = 0.1, dt_scale: float = 1.0):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, bias=True, kernel_size=d_conv,
                                groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        dt_init_std = self.dt_rank ** -0.5 * dt_scale
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
                       + math.log(dt_min)).clamp(min=dt_min)
        inv_dt = dt + torch.log(-torch.expm1(-dt))          # inverse softplus
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seqlen = x.shape[1]
        x, z = self.in_proj(x).chunk(2, dim=-1)                         # [B, L, d_inner] each
        x = self.conv1d(x.transpose(1, 2))[..., :seqlen].transpose(1, 2)
        x = F.silu(x)
        y = self.selective_scan(x)
        return self.out_proj(y * F.silu(z))

    def selective_scan(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        dt, B, C = torch.split(self.x_proj(x), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt)).transpose(1, 2)               # [B, d_inner, L]
        A = (-torch.exp(self.A_log.float())).unsqueeze(0).expand(batch, -1, -1)   # [B, d_inner, d_state]
        dt_A = torch.exp(torch.einsum('bdn,bdl->bdnl', A, dt))          # [B, d_inner, d_state, L]
        dt_B = torch.einsum('bdl,bnl->bdnl', dt, B.transpose(1, 2))
        x = x.transpose(1, 2)                                            # [B, d_inner, L]
        y = self._scan(x, dt_A, dt_B, C.transpose(1, 2))
        y = y + x * self.D.float().unsqueeze(0).unsqueeze(-1)
        return y.transpose(1, 2)

    @staticmethod
    def _scan(x, dt_A, dt_B, C):
        batch, d_inner, seqlen = x.shape
        h = torch.zeros(batch, d_inner, dt_A.shape[2], device=x.device, dtype=x.dtype)
        states = []
        for i in range(seqlen):
            h = h * dt_A[:, :, :, i] + dt_B[:, :, :, i] * x[:, :, i:i + 1]
            states.append(h)
        return torch.einsum('bdnl,bnl->bdl', torch.stack(states, dim=-1), C)


class CausalTransformerEncoder(nn.Module):
    """Transformer encoder with sinusoidal positions and a causal mask."""

    def __init__(self, d_model: int, nhead: int = 4, num_layers: int = 2, dropout: float = 0.1,
                 max_len: int = 64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * (div_term[:-1] if d_model % 2 == 1 else div_term))
        self.register_buffer('pe', pe.unsqueeze(0))
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
                                           dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        x = x + self.pe[:, :T, :]
        mask = torch.triu(torch.full((T, T), float('-inf'), device=x.device), diagonal=1)
        return self.transformer(x, mask=mask)


def temporal_encoder(kind: str, d_model: int) -> nn.Module:
    if kind == 'mamba':
        return MambaLayer(d_model=d_model, d_state=16, d_conv=4, expand=2)
    if kind == 'transformer':
        nhead = 4 if d_model % 4 == 0 else (2 if d_model % 2 == 0 else 1)
        return CausalTransformerEncoder(d_model, nhead=nhead)
    raise ValueError(f"Unknown temporal encoder {kind!r}; choose 'mamba' or 'transformer'.")


# ---------------------------------------------------------------------------
# Graph attention (GATv2)
# ---------------------------------------------------------------------------
class GATLayer(nn.Module):
    """GATv2 attention over the given edges; heads are concatenated."""

    def __init__(self, in_features: int, out_features: int, num_heads: int = 1, dropout: float = 0.1,
                 alpha: float = 0.2):
        super().__init__()
        self.W_src = nn.Parameter(torch.empty(num_heads, in_features, out_features))
        self.W_dst = nn.Parameter(torch.empty(num_heads, in_features, out_features))
        self.a = nn.Parameter(torch.empty(num_heads, out_features, 1))
        self.bias = nn.Parameter(torch.empty(num_heads * out_features))
        self.dropout_layer = nn.Dropout(dropout)
        self.leakyrelu = nn.LeakyReLU(alpha)
        nn.init.xavier_uniform_(self.W_src)
        nn.init.xavier_uniform_(self.W_dst)
        nn.init.xavier_uniform_(self.a)
        nn.init.constant_(self.bias, 0)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        x_src = torch.matmul(x.unsqueeze(0), self.W_src)                 # [H, N, out]
        x_dst = torch.matmul(x.unsqueeze(0), self.W_dst)
        src, dst = edge_index[0], edge_index[1]
        score = torch.matmul(self.leakyrelu(x_src[:, src] + x_dst[:, dst]), self.a).squeeze(-1)  # [H, E]
        score = score * edge_attr.unsqueeze(0)
        alpha = self.dropout_layer(self._softmax_per_node(score, dst, N))
        H, E = alpha.shape
        out_f = x_src.shape[-1]
        messages = alpha.unsqueeze(-1) * x_src[:, src]                   # [H, E, out]
        out = torch.zeros(H, N, out_f, device=x.device, dtype=x_src.dtype)
        out.scatter_add_(1, dst.unsqueeze(0).unsqueeze(-1).expand(H, E, out_f), messages)
        return out.transpose(0, 1).contiguous().view(N, -1) + self.bias

    @staticmethod
    def _softmax_per_node(score: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
        H, E = score.shape
        idx = dst.unsqueeze(0).expand(H, E)
        smax = torch.full((H, num_nodes), float('-inf'), device=score.device)
        smax.scatter_reduce_(1, idx, score, reduce='amax')
        e = torch.exp(score - smax.gather(1, idx))
        total = torch.zeros(H, num_nodes, device=score.device, dtype=score.dtype)
        total.scatter_add_(1, idx, e)
        return e / (total.gather(1, idx) + 1e-16)


class MultiHeadGATLayer(nn.Module):
    """GATv2 heads + dropout + residual (projected if needed) + LayerNorm."""

    def __init__(self, in_features: int, out_features: int, num_heads: int = 4, dropout: float = 0.1,
                 alpha: float = 0.2):
        super().__init__()
        self.gat = GATLayer(in_features, out_features // num_heads, num_heads=num_heads,
                            dropout=dropout, alpha=alpha)
        self.residual_proj = nn.Linear(in_features, out_features) if in_features != out_features else None
        self.norm = nn.LayerNorm(out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr):
        out = self.dropout(self.gat(x, edge_index, edge_attr))
        res = self.residual_proj(x) if self.residual_proj is not None else x
        return self.norm(out + res)


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
class TTGModel(nn.Module):
    """Time-then-Graph hazard model; forward returns hazard logits [B, num_bins]."""

    def __init__(self, num_units: int, unit_features: int, num_global_features: int, num_bins: int,
                 temporal: str, unit_types: Sequence[int], num_unit_types: int,
                 unit_embedding_dim: int = 8, unit_readout_dim: int = 8,
                 d_model: int = 128, d_gat: int = 64, temporal_dim: int = 32, dropout: float = 0.1,
                 num_outputs: int = 2, num_classes: int = 3):
        super().__init__()
        if len(unit_types) != num_units:
            raise ValueError(f"unit_types has {len(unit_types)} entries for {num_units} units")
        self.num_units = num_units
        self.d_model = d_model
        self.d_gat = d_gat
        self.temporal_dim = temporal_dim
        # Parameters are created in this order so that a given seed gives the same initial weights.
        self.node_type_embedding = nn.Embedding(num_unit_types, 2)
        self.unit_embedding = nn.Embedding(num_units, unit_embedding_dim)
        self.time_encoder = nn.Linear(1, 2)
        self.input_projection = nn.Linear(unit_features + 4 + unit_embedding_dim, temporal_dim)
        self.mamba = temporal_encoder(temporal, temporal_dim)     # name kept for checkpoint keys
        self.mamba_projection = nn.Linear(temporal_dim, d_model)
        self.mamba_layer_norm = nn.LayerNorm(d_model)
        self.gat = MultiHeadGATLayer(d_model, d_gat, num_heads=4, dropout=dropout)
        self.global_dropout = nn.Dropout(dropout)
        self.global_projection = nn.Linear(num_global_features, d_gat)
        self.unit_readout_proj = nn.Linear(d_gat, unit_readout_dim)
        self.trunk = nn.Sequential(nn.Linear(num_units * unit_readout_dim + d_gat, 64), nn.ReLU(),
                                   nn.Dropout(dropout))
        self.reg_head = nn.Linear(64, num_outputs)                # unused (see the module note)
        self.class_head = nn.Linear(64, num_classes)              # unused (see the module note)
        self.hazard_head = nn.Linear(64, num_bins)
        nn.init.constant_(self.hazard_head.bias, -2.2)            # ~10% baseline hazard per bin
        nn.init.xavier_uniform_(self.hazard_head.weight)
        self.register_buffer('node_types', torch.tensor([int(t) for t in unit_types], dtype=torch.long))

    def forward(self, node_features: torch.Tensor, global_features: torch.Tensor, delta_t: torch.Tensor,
                visit_lengths: torch.Tensor) -> torch.Tensor:
        B, U, T, _ = node_features.shape
        # unit features + unit type + gap encoding + unit identity
        type_emb = self.node_type_embedding(self.node_types)[None, :, None, :].expand(B, -1, T, -1)
        time_emb = self.time_encoder(delta_t.unsqueeze(1).unsqueeze(-1)).expand(-1, U, -1, -1)
        unit_emb = self.unit_embedding.weight[None, :, None, :].expand(B, -1, T, -1)
        x = self.input_projection(torch.cat([node_features, type_emb, time_emb, unit_emb], dim=-1))
        # temporal encoder per unit; keep the last real step
        out = self.mamba(x.view(B * U, T, self.temporal_dim))
        last = out[torch.arange(B * U, device=x.device), visit_lengths.repeat_interleave(U) - 1]
        h = self.mamba_layer_norm(self.mamba_projection(last).view(B, U, self.d_model))
        # graph attention with self-loop edges only (the units of all samples, stacked)
        loops = torch.arange(B * U, device=x.device)
        g = self.gat(h.reshape(B * U, self.d_model), torch.stack([loops, loops]),
                     torch.ones(B * U, device=x.device))
        units = self.unit_readout_proj(g.view(B, U, self.d_gat)).reshape(B, -1)
        glob = self.global_projection(self.global_dropout(global_features))
        return self.hazard_head(self.trunk(torch.cat([units, glob], dim=-1)))


class TTGHazardNet(nn.Module):
    """Wrapper whose attribute name ('net') fixes the checkpoint keys."""

    def __init__(self, num_global: int, temporal: str, layout, unit_dim: int = 8, readout_dim: int = 8):
        super().__init__()
        self.net = TTGModel(num_units=layout.num_units, unit_features=layout.num_feats,
                            num_global_features=num_global, num_bins=layout.num_bins, temporal=temporal,
                            unit_types=layout.unit_types, num_unit_types=layout.num_unit_types,
                            unit_embedding_dim=unit_dim, unit_readout_dim=readout_dim)

    def forward(self, node_features, global_features, delta_t, visit_lengths):
        return self.net(node_features, global_features, delta_t, visit_lengths)
