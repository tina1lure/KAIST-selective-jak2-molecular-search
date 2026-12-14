import os, glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from safetensors.torch import load_file

ATOM_LIST = [5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53]
HYB_LIST = [
    Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
BOND_LIST = [
    Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC,
]

def _oh(val, choices):
    out = [0] * (len(choices) + 1)
    try:
        idx = choices.index(val)
    except ValueError:
        idx = len(choices)
    out[idx] = 1
    return out

def _atom_f(atom):
    ri = atom.GetOwningMol().GetRingInfo()
    idx = atom.GetIdx()
    return (
        _oh(atom.GetAtomicNum(), ATOM_LIST)
        + _oh(min(atom.GetTotalDegree(), 5), [0,1,2,3,4,5])
        + _oh(atom.GetFormalCharge(), [-2,-1,0,1,2])
        + _oh(min(atom.GetTotalNumHs(), 4), [0,1,2,3,4])
        + _oh(atom.GetHybridization(), HYB_LIST)
        + [
            int(atom.GetIsAromatic()), int(atom.IsInRing()),
            int(ri.IsAtomInRingOfSize(idx, 3)), int(ri.IsAtomInRingOfSize(idx, 4)),
            int(ri.IsAtomInRingOfSize(idx, 5)), int(ri.IsAtomInRingOfSize(idx, 6)),
            int(ri.IsAtomInRingOfSize(idx, 7)),
            int(atom.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED),
            min(int(round(atom.GetMass() * 0.5)), 255) * 0.01,
        ]
    )

def _bond_f(bond):
    ri = bond.GetOwningMol().GetRingInfo()
    bidx = bond.GetIdx()
    return (
        _oh(bond.GetBondType(), BOND_LIST)
        + [
            int(bond.GetIsConjugated()), int(bond.IsInRing()),
            int(ri.IsBondInRingOfSize(bidx, 3)), int(ri.IsBondInRingOfSize(bidx, 4)),
            int(ri.IsBondInRingOfSize(bidx, 5)), int(ri.IsBondInRingOfSize(bidx, 6)),
            int(bond.GetStereo() != Chem.rdchem.BondStereo.STEREONONE),
        ]
    )

class SwiGLUBlock(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.w12 = nn.Linear(dim, hidden_dim * 2)
        self.w3 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        h = self.norm(x)
        u, v = self.w12(h).chunk(2, dim=-1)
        return x + self.drop(self.w3(F.silu(u) * v))

class HybridFusionDMPNN(nn.Module):
    def __init__(self, atom_fdim=47, bond_fdim=12, tab_fdim=6385, g_hidden=512, g_depth=6, t_hidden=768, out_dim=58, dropout=0.15):
        super().__init__()
        self.atom_proj = nn.Linear(atom_fdim, g_hidden)
        self.edge_init = nn.Linear(atom_fdim + bond_fdim, g_hidden)
        self.mp_layers = nn.ModuleList([nn.Linear(g_hidden, g_hidden) for _ in range(g_depth)])
        self.mp_norms = nn.ModuleList([nn.LayerNorm(g_hidden) for _ in range(g_depth)])
        self.node_out = nn.Sequential(nn.Linear(atom_fdim + g_hidden, g_hidden), nn.SiLU(), nn.LayerNorm(g_hidden))
        self.attn_gate = nn.Linear(g_hidden, 4)
        self.tab_in = nn.Sequential(nn.Linear(tab_fdim, t_hidden), nn.SiLU(), nn.Dropout(dropout))
        self.tab_blocks = nn.ModuleList([SwiGLUBlock(t_hidden, int(t_hidden * 1.5), dropout=dropout) for _ in range(3)])
        self.graph_compress = nn.Sequential(nn.Linear(g_hidden * 6, t_hidden), nn.SiLU(), nn.LayerNorm(t_hidden))
        self.film = nn.Linear(t_hidden, t_hidden * 2)
        self.fusion_block = SwiGLUBlock(t_hidden * 2, t_hidden * 2, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(t_hidden * 2), nn.Linear(t_hidden * 2, out_dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, atom_x, edge_src, edge_dst, rev_edge, edge_attr, batch_idx, num_mols, x_tab):
        n_atoms = atom_x.size(0)
        if edge_src.numel() > 0:
            h0 = F.silu(self.edge_init(torch.cat([atom_x[edge_src], edge_attr], dim=-1)))
            h = h0
            for layer, norm in zip(self.mp_layers, self.mp_norms):
                agg = torch.zeros(n_atoms, h.size(-1), device=h.device, dtype=h.dtype)
                agg.index_add_(0, edge_dst, h)
                msg = agg[edge_src] - h[rev_edge]
                h = norm(h + self.drop(F.silu(layer(msg) + h0)))
            m_atom = torch.zeros(n_atoms, h.size(-1), device=h.device, dtype=h.dtype)
            m_atom.index_add_(0, edge_dst, h)
        else:
            m_atom = torch.zeros(n_atoms, self.atom_proj.out_features, device=atom_x.device, dtype=atom_x.dtype)
        h_v = self.node_out(torch.cat([atom_x, m_atom], dim=-1))
        counts = torch.zeros(num_mols, 1, device=h_v.device, dtype=h_v.dtype)
        counts.index_add_(0, batch_idx, torch.ones(n_atoms, 1, device=h_v.device, dtype=h_v.dtype))
        counts = counts.clamp(min=1.0)
        sum_pool = torch.zeros(num_mols, h_v.size(-1), device=h_v.device, dtype=h_v.dtype)
        sum_pool.index_add_(0, batch_idx, h_v)
        mean_pool = sum_pool / counts
        scaled_sum = sum_pool / counts.sqrt()
        logits = self.attn_gate(h_v).float()
        max_pm = torch.full((num_mols, 4), -1e9, device=h_v.device, dtype=torch.float32)
        max_pm.scatter_reduce_(0, batch_idx.unsqueeze(-1).expand(-1, 4), logits, reduce="amax", include_self=True)
        exp_w = torch.exp((logits - max_pm[batch_idx]).clamp(max=20.0))
        denom = torch.zeros(num_mols, 4, device=h_v.device, dtype=torch.float32)
        denom.index_add_(0, batch_idx, exp_w)
        alpha = (exp_w / denom[batch_idx].clamp(min=1e-8)).to(h_v.dtype)
        attn_pools = [torch.zeros(num_mols, h_v.size(-1), device=h_v.device, dtype=h_v.dtype).index_add(0, batch_idx, h_v * alpha[:, k:k+1]) for k in range(4)]
        g_vec = self.graph_compress(torch.cat([mean_pool, scaled_sum] + attn_pools, dim=-1))
        t_vec = self.tab_in(x_tab)
        for blk in self.tab_blocks:
            t_vec = blk(t_vec)
        gamma, beta = self.film(t_vec).chunk(2, dim=-1)
        g_mod = g_vec * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta
        return self.head(self.fusion_block(torch.cat([g_mod, t_vec], dim=-1)))

class GINEVirtualNodeFusion(nn.Module):
    def __init__(self, atom_fdim=47, bond_fdim=12, tab_fdim=6385, g_hidden=448, g_depth=5, t_hidden=768, out_dim=58, dropout=0.16):
        super().__init__()
        self.g_hidden = g_hidden
        self.node_enc = nn.Sequential(nn.Linear(atom_fdim, g_hidden), nn.SiLU(), nn.LayerNorm(g_hidden))
        self.edge_enc = nn.Sequential(nn.Linear(bond_fdim, g_hidden), nn.SiLU(), nn.LayerNorm(g_hidden))
        self.eps = nn.ParameterList([nn.Parameter(torch.zeros(1)) for _ in range(g_depth)])
        self.node_mlps = nn.ModuleList([nn.Sequential(nn.Linear(g_hidden, g_hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(g_hidden, g_hidden)) for _ in range(g_depth)])
        self.node_norms = nn.ModuleList([nn.LayerNorm(g_hidden) for _ in range(g_depth)])
        self.vn_mlps = nn.ModuleList([nn.Sequential(nn.Linear(g_hidden, g_hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(g_hidden, g_hidden), nn.LayerNorm(g_hidden)) for _ in range(g_depth)])
        self.attn_gate = nn.Linear(g_hidden, 4)
        self.tab_in = nn.Sequential(nn.Dropout(0.05), nn.Linear(tab_fdim, t_hidden), nn.SiLU(), nn.Dropout(dropout))
        self.tab_blocks = nn.ModuleList([SwiGLUBlock(t_hidden, int(t_hidden * 1.5), dropout=dropout) for _ in range(3)])
        self.graph_proj = nn.Sequential(nn.Linear(g_hidden * 7, t_hidden), nn.SiLU(), nn.LayerNorm(t_hidden))
        self.film = nn.Linear(t_hidden, t_hidden * 2)
        self.fusion = SwiGLUBlock(t_hidden * 2, t_hidden * 2, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(t_hidden * 2), nn.Linear(t_hidden * 2, out_dim))

    def forward(self, atom_x, edge_src, edge_dst, edge_attr, batch_idx, num_mols, x_tab):
        n_atoms = atom_x.size(0)
        h = self.node_enc(atom_x)
        e = self.edge_enc(edge_attr) if edge_src.numel() > 0 else None
        vn = torch.zeros(num_mols, self.g_hidden, device=h.device, dtype=h.dtype)
        counts = torch.zeros(num_mols, 1, device=h.device, dtype=h.dtype)
        counts.index_add_(0, batch_idx, torch.ones(n_atoms, 1, device=h.device, dtype=h.dtype))
        counts = counts.clamp(min=1.0)
        for k in range(len(self.node_mlps)):
            h_in = h + vn[batch_idx]
            if edge_src.numel() > 0:
                msg = F.silu(h_in[edge_src] + e)
                agg = torch.zeros(n_atoms, self.g_hidden, device=h.device, dtype=h.dtype)
                agg.index_add_(0, edge_dst, msg)
            else:
                agg = torch.zeros_like(h_in)
            h = self.node_norms[k](h + self.node_mlps[k]((1.0 + self.eps[k]) * h_in + agg))
            g_sum = torch.zeros(num_mols, self.g_hidden, device=h.device, dtype=h.dtype)
            g_sum.index_add_(0, batch_idx, h)
            vn = vn + self.vn_mlps[k](vn + g_sum / counts)
        sum_pool = torch.zeros(num_mols, self.g_hidden, device=h.device, dtype=h.dtype)
        sum_pool.index_add_(0, batch_idx, h)
        mean_pool = sum_pool / counts
        scaled_sum = sum_pool / counts.sqrt()
        logits = self.attn_gate(h).float()
        max_pm = torch.full((num_mols, 4), -1e9, device=h.device, dtype=torch.float32)
        max_pm.scatter_reduce_(0, batch_idx.unsqueeze(-1).expand(-1, 4), logits, reduce="amax", include_self=True)
        exp_w = torch.exp((logits - max_pm[batch_idx]).clamp(max=20.0))
        denom = torch.zeros(num_mols, 4, device=h.device, dtype=torch.float32)
        denom.index_add_(0, batch_idx, exp_w)
        alpha = (exp_w / denom[batch_idx].clamp(min=1e-8)).to(h.dtype)
        attn_pools = [torch.zeros(num_mols, self.g_hidden, device=h.device, dtype=h.dtype).index_add(0, batch_idx, h * alpha[:, k:k+1]) for k in range(4)]
        g_vec = self.graph_proj(torch.cat([mean_pool, scaled_sum, vn] + attn_pools, dim=-1))
        t_vec = self.tab_in(x_tab)
        for blk in self.tab_blocks:
            t_vec = blk(t_vec)
        gamma, beta = self.film(t_vec).chunk(2, dim=-1)
        g_mod = g_vec * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta
        return self.head(self.fusion(torch.cat([g_mod, t_vec], dim=-1)))

class MegaGraphEnsemble:
    def __init__(self, artifact_dir, device):
        self.device = device
        self.hybrid_models = []
        self.gine_models = []
        self.hybrid6_models = []
        for p in sorted(glob.glob(os.path.join(str(artifact_dir), "hybrid_v5_*.safetensors"))):
            sd = load_file(p)
            dm, ds = sd.pop("_desc_mean").numpy(), sd.pop("_desc_std").numpy()
            ym, ys = sd.pop("_y_mean").numpy(), sd.pop("_y_std").numpy()
            m = HybridFusionDMPNN().to(device).eval()
            m.load_state_dict(sd)
            self.hybrid_models.append((m, dm, ds, ym, ys, 3.2))
        for p in sorted(glob.glob(os.path.join(str(artifact_dir), "hybrid_v6_*.safetensors"))):
            sd = load_file(p)
            dm, ds = sd.pop("_desc_mean").numpy(), sd.pop("_desc_std").numpy()
            ym, ys = sd.pop("_y_mean").numpy(), sd.pop("_y_std").numpy()
            m = HybridFusionV6().to(device).eval()
            m.load_state_dict(sd)
            self.hybrid6_models.append((m, dm, ds, ym, ys, 2.4))
        for p in sorted(glob.glob(os.path.join(str(artifact_dir), "gine_vn_v8_*.safetensors"))):
            sd = load_file(p)
            dm, ds = sd.pop("_desc_mean").numpy(), sd.pop("_desc_std").numpy()
            ym, ys = sd.pop("_y_mean").numpy(), sd.pop("_y_std").numpy()
            m = GINEVirtualNodeFusion().to(device).eval()
            m.load_state_dict(sd)
            self.gine_models.append((m, dm, ds, ym, ys, 1.8))

    @torch.no_grad()
    def predict_batch(self, smiles_list, fp_log, desc_raw):
        if not self.hybrid_models and not self.gine_models:
            return [], []
        ax_l, es_l, ed_l, re_l, ea_l, bi_l = [], [], [], [], [], []
        ao, eo = 0, 0
        for b, smi in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumAtoms() == 0:
                ax_l.append([0.0]*47); bi_l.append(np.full(1, b, dtype=np.int64)); ao += 1; continue
            na = mol.GetNumAtoms()
            for a in mol.GetAtoms(): ax_l.append(_atom_f(a))
            bi_l.append(np.full(na, b, dtype=np.int64))
            ce = 0
            for bond in mol.GetBonds():
                u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                bf = _bond_f(bond)
                es_l.append(u + ao); ed_l.append(v + ao); ea_l.append(bf); re_l.append(eo + ce + 1)
                es_l.append(v + ao); ed_l.append(u + ao); ea_l.append(bf); re_l.append(eo + ce)
                ce += 2
            ao += na; eo += ce
        at = torch.tensor(ax_l, dtype=torch.float32, device=self.device)
        bt = torch.from_numpy(np.concatenate(bi_l, axis=0)).to(self.device)
        if es_l:
            est = torch.tensor(es_l, dtype=torch.int64, device=self.device)
            edt = torch.tensor(ed_l, dtype=torch.int64, device=self.device)
            ert = torch.tensor(re_l, dtype=torch.int64, device=self.device)
            eat = torch.tensor(ea_l, dtype=torch.float32, device=self.device)
        else:
            est = edt = ert = torch.zeros(0, dtype=torch.int64, device=self.device)
            eat = torch.zeros((0, 12), dtype=torch.float32, device=self.device)

        outs, weights = [], []
        for m, dm, ds, ym, ys, w in self.hybrid_models:
            dn = ((desc_raw - dm) / ds).clip(-10.0, 10.0).astype(np.float32)
            tab = torch.from_numpy(np.concatenate([fp_log, dn], axis=1)).to(self.device)
            p = m(at, est, edt, ert, eat, bt, len(smiles_list), tab)
            outs.append(p.float().cpu().numpy() * ys + ym)
            weights.append(w)
        for m, dm, ds, ym, ys, w in self.hybrid6_models:
            dn = ((desc_raw - dm) / ds).clip(-10.0, 10.0).astype(np.float32)
            tab = torch.from_numpy(np.concatenate([fp_log, dn], axis=1)).to(self.device)
            p = m(at, est, edt, ert, eat, bt, len(smiles_list), tab)
            outs.append(p.float().cpu().numpy() * ys + ym)
            weights.append(w)
        for m, dm, ds, ym, ys, w in self.gine_models:
            dn = ((desc_raw - dm) / ds).clip(-10.0, 10.0).astype(np.float32)
            tab = torch.from_numpy(np.concatenate([fp_log, dn], axis=1)).to(self.device)
            p = m(at, est, edt, eat, bt, len(smiles_list), tab)
            outs.append(p.float().cpu().numpy() * ys + ym)
            weights.append(w)
        return outs, weights

class HybridFusionV6(nn.Module):
    def __init__(self, atom_fdim=47, bond_fdim=12, tab_fdim=6385, g_hidden=640, g_depth=6, t_hidden=1024, out_dim=58, dropout=0.22):
        super().__init__()
        self.g_hidden = g_hidden
        self.edge_init = nn.Linear(atom_fdim + bond_fdim, g_hidden)
        self.mp_layers = nn.ModuleList([nn.Linear(g_hidden, g_hidden) for _ in range(g_depth)])
        self.mp_norms = nn.ModuleList([nn.LayerNorm(g_hidden) for _ in range(g_depth)])
        self.node_out = nn.Sequential(
            nn.Linear(atom_fdim + g_hidden, g_hidden), nn.SiLU(), nn.LayerNorm(g_hidden), nn.Dropout(dropout * 0.5)
        )
        self.attn_gate = nn.Linear(g_hidden, 4)
        self.tab_in = nn.Sequential(
            nn.Dropout(0.08), nn.Linear(tab_fdim, t_hidden), nn.SiLU(), nn.Dropout(dropout)
        )
        self.tab_blocks = nn.ModuleList([SwiGLUBlock(t_hidden, int(t_hidden * 1.5), dropout=dropout) for _ in range(3)])
        self.graph_compress = nn.Sequential(
            nn.Linear(g_hidden * 6, t_hidden), nn.SiLU(), nn.LayerNorm(t_hidden), nn.Dropout(dropout * 0.5)
        )
        self.film = nn.Linear(t_hidden, t_hidden * 2)
        self.fusion_blocks = nn.ModuleList([SwiGLUBlock(t_hidden * 2, t_hidden * 2, dropout=dropout) for _ in range(2)])
        self.head = nn.Sequential(nn.LayerNorm(t_hidden * 2), nn.Linear(t_hidden * 2, out_dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, atom_x, edge_src, edge_dst, rev_edge, edge_attr, batch_idx, num_mols, x_tab):
        n_atoms = atom_x.size(0)
        if edge_src.numel() > 0:
            h0 = F.silu(self.edge_init(torch.cat([atom_x[edge_src], edge_attr], dim=-1)))
            h = h0
            for layer, norm in zip(self.mp_layers, self.mp_norms):
                agg = torch.zeros(n_atoms, h.size(-1), device=h.device, dtype=h.dtype)
                agg.index_add_(0, edge_dst, h)
                msg = agg[edge_src] - h[rev_edge]
                h = norm(h + self.drop(F.silu(layer(msg) + h0)))
            m_atom = torch.zeros(n_atoms, h.size(-1), device=h.device, dtype=h.dtype)
            m_atom.index_add_(0, edge_dst, h)
        else:
            m_atom = torch.zeros(n_atoms, self.g_hidden, device=atom_x.device, dtype=atom_x.dtype)
        h_v = self.node_out(torch.cat([atom_x, m_atom], dim=-1))
        counts = torch.zeros(num_mols, 1, device=h_v.device, dtype=h_v.dtype)
        counts.index_add_(0, batch_idx, torch.ones(n_atoms, 1, device=h_v.device, dtype=h_v.dtype))
        counts = counts.clamp(min=1.0)
        sum_pool = torch.zeros(num_mols, h_v.size(-1), device=h_v.device, dtype=h_v.dtype)
        sum_pool.index_add_(0, batch_idx, h_v)
        mean_pool = sum_pool / counts
        scaled_sum = sum_pool / counts.sqrt()
        logits = self.attn_gate(h_v).float()
        max_pm = torch.full((num_mols, 4), -1e9, device=h_v.device, dtype=torch.float32)
        max_pm.scatter_reduce_(0, batch_idx.unsqueeze(-1).expand(-1, 4), logits, reduce="amax", include_self=True)
        exp_w = torch.exp((logits - max_pm[batch_idx]).clamp(max=20.0))
        denom = torch.zeros(num_mols, 4, device=h_v.device, dtype=torch.float32)
        denom.index_add_(0, batch_idx, exp_w)
        alpha = (exp_w / denom[batch_idx].clamp(min=1e-8)).to(h_v.dtype)
        attn_pools = [torch.zeros(num_mols, h_v.size(-1), device=h_v.device, dtype=h_v.dtype).index_add(0, batch_idx, h_v * alpha[:, k:k+1]) for k in range(4)]
        g_vec = self.graph_compress(torch.cat([mean_pool, scaled_sum] + attn_pools, dim=-1))
        t_vec = self.tab_in(x_tab)
        for blk in self.tab_blocks:
            t_vec = blk(t_vec)
        gamma, beta = self.film(t_vec).chunk(2, dim=-1)
        g_mod = g_vec * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta
        fused = torch.cat([g_mod, t_vec], dim=-1)
        for blk in self.fusion_blocks:
            fused = blk(fused)
        return self.head(fused)
