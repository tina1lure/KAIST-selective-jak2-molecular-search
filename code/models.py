"""PyTorch architectures for multi-task DOCKSTRING prediction: ResNetMLP & D-MPNN."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h1, h2 = self.fc1(h).chunk(2, dim=-1)
        h = F.silu(h1) * h2  # SwiGLU gating
        h = self.drop(h)
        h = self.fc2(h)
        return x + self.drop(h)


class MultiTaskResNetMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 58, hidden: int = 1280, n_blocks: int = 4, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([ResBlock(hidden, dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.out_norm(h))


class DMPNN(nn.Module):
    """Pure-PyTorch Directed Message Passing Neural Network (Chemprop-style) + RDKit 2D descriptors."""
    def __init__(self, atom_dim: int = 40, bond_dim: int = 9, desc_dim: int = 74,
                 hidden: int = 512, depth: int = 5, out_dim: int = 58, dropout: float = 0.10):
        super().__init__()
        self.hidden = hidden
        self.depth = depth
        self.W_i = nn.Linear(atom_dim + bond_dim, hidden, bias=False)
        self.W_h = nn.Linear(hidden, hidden, bias=False)
        self.W_o = nn.Linear(atom_dim + hidden, hidden)
        self.edge_norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(depth - 1)])
        self.atom_norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.desc_proj = nn.Sequential(
            nn.Linear(desc_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        readout_dim = hidden * 2 + 256  # mean + sum/sqrt(N) + desc
        self.readout = nn.Sequential(
            nn.Linear(readout_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, af, bf, src, dst, rev, mol_idx, num_mols: int, desc):
        num_atoms = af.size(0)
        if src.numel() > 0:
            edge_in = torch.cat([af[src], bf], dim=-1)
            h0 = F.silu(self.W_i(edge_in))
            h = h0
            for step in range(self.depth - 1):
                # sum incoming messages to each atom dst
                atom_msg = torch.zeros((num_atoms, self.hidden), device=af.device, dtype=h.dtype)
                atom_msg.index_add_(0, dst, h)
                # message for directed edge (u -> v) is sum_{w -> u} h_{w->u} - h_{v->u}
                msg = atom_msg[src] - h[rev]
                h = self.edge_norms[step](F.silu(h0 + self.W_h(msg)))
                h = self.drop(h)
            atom_msg = torch.zeros((num_atoms, self.hidden), device=af.device, dtype=h.dtype)
            atom_msg.index_add_(0, dst, h)
        else:
            atom_msg = torch.zeros((num_atoms, self.hidden), device=af.device, dtype=af.dtype)

        atom_h = self.atom_norm(F.silu(self.W_o(torch.cat([af, atom_msg], dim=-1))))

        # Graph pooling: mean + sum/sqrt(count)
        sum_pool = torch.zeros((num_mols, self.hidden), device=af.device, dtype=atom_h.dtype)
        sum_pool.index_add_(0, mol_idx, atom_h)
        counts = torch.zeros((num_mols, 1), device=af.device, dtype=atom_h.dtype)
        counts.index_add_(0, mol_idx, torch.ones((num_atoms, 1), device=af.device, dtype=atom_h.dtype))
        counts = counts.clamp(min=1.0)
        mean_pool = sum_pool / counts
        norm_sum_pool = sum_pool / torch.sqrt(counts)

        d_h = self.desc_proj(desc)
        return self.readout(torch.cat([mean_pool, norm_sum_pool, d_h], dim=-1))
