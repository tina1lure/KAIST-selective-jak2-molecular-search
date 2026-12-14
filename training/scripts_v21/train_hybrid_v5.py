from pathlib import Path
import os
import sys
import math
import time
import copy
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from safetensors.torch import save_file

CACHE = os.environ.get("AICHEM_CACHE_DIR", str(Path(__file__).resolve().parents[2] / "cache"))
CKPT_DIR = str(Path(__file__).resolve().parents[2] / "artifacts")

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
        h = F.silu(u) * v
        return x + self.drop(self.w3(h))

class HybridFusionDMPNN(nn.Module):
    def __init__(self, atom_fdim=47, bond_fdim=12, tab_fdim=6385, g_hidden=512, g_depth=6, t_hidden=768, out_dim=58, dropout=0.15):
        super().__init__()
        self.atom_proj = nn.Linear(atom_fdim, g_hidden)
        self.edge_init = nn.Linear(atom_fdim + bond_fdim, g_hidden)
        self.mp_layers = nn.ModuleList([nn.Linear(g_hidden, g_hidden) for _ in range(g_depth)])
        self.mp_norms = nn.ModuleList([nn.LayerNorm(g_hidden) for _ in range(g_depth)])
        self.node_out = nn.Sequential(
            nn.Linear(atom_fdim + g_hidden, g_hidden),
            nn.SiLU(),
            nn.LayerNorm(g_hidden),
        )
        self.attn_gate = nn.Linear(g_hidden, 4)  # 4-head attentive graph pooling

        self.tab_in = nn.Sequential(
            nn.Linear(tab_fdim, t_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.tab_blocks = nn.ModuleList([
            SwiGLUBlock(t_hidden, int(t_hidden * 1.5), dropout=dropout) for _ in range(3)
        ])

        graph_pool_dim = g_hidden * 6  # mean + scaled_sum + 4 attention heads
        self.graph_compress = nn.Sequential(
            nn.Linear(graph_pool_dim, t_hidden),
            nn.SiLU(),
            nn.LayerNorm(t_hidden),
        )
        self.film = nn.Linear(t_hidden, t_hidden * 2)
        self.fusion_block = SwiGLUBlock(t_hidden * 2, t_hidden * 2, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(t_hidden * 2),
            nn.Linear(t_hidden * 2, out_dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, atom_x, edge_src, edge_dst, rev_edge, edge_attr, batch_idx, num_mols, x_tab):
        # atom_x: (N_a, 47), edge_attr: (N_e, 12)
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

        # Mean + sqrt-scaled sum + 4-head softmax attention readout
        counts = torch.zeros(num_mols, 1, device=h_v.device, dtype=h_v.dtype)
        counts.index_add_(0, batch_idx, torch.ones(n_atoms, 1, device=h_v.device, dtype=h_v.dtype))
        counts = counts.clamp(min=1.0)

        sum_pool = torch.zeros(num_mols, h_v.size(-1), device=h_v.device, dtype=h_v.dtype)
        sum_pool.index_add_(0, batch_idx, h_v)
        mean_pool = sum_pool / counts
        scaled_sum = sum_pool / counts.sqrt()

        logits = self.attn_gate(h_v).float()  # (N_a, 4)
        max_per_mol = torch.full((num_mols, 4), -1e9, device=h_v.device, dtype=torch.float32)
        max_per_mol.scatter_reduce_(0, batch_idx.unsqueeze(-1).expand(-1, 4), logits, reduce="amax", include_self=True)
        exp_w = torch.exp((logits - max_per_mol[batch_idx]).clamp(max=20.0))
        denom = torch.zeros(num_mols, 4, device=h_v.device, dtype=torch.float32)
        denom.index_add_(0, batch_idx, exp_w)
        alpha = (exp_w / denom[batch_idx].clamp(min=1e-8)).to(h_v.dtype)  # (N_a, 4)

        attn_pools = []
        for k in range(4):
            ap = torch.zeros(num_mols, h_v.size(-1), device=h_v.device, dtype=h_v.dtype)
            ap.index_add_(0, batch_idx, h_v * alpha[:, k:k+1])
            attn_pools.append(ap)

        g_vec = self.graph_compress(torch.cat([mean_pool, scaled_sum] + attn_pools, dim=-1))

        t_vec = self.tab_in(x_tab)
        for blk in self.tab_blocks:
            t_vec = blk(t_vec)

        gamma, beta = self.film(t_vec).chunk(2, dim=-1)
        g_mod = g_vec * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta
        fused = self.fusion_block(torch.cat([g_mod, t_vec], dim=-1))
        return self.head(fused)

class HybridDataset(Dataset):
    def __init__(self, indices):
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return int(self.indices[i])

def make_collate(graphs, X_fp, X_desc_norm, Y_norm):
    atom_x_all = graphs["atom_x"]
    edge_src_all = graphs["edge_src"]
    edge_dst_all = graphs["edge_dst"]
    rev_edge_all = graphs["rev_edge"]
    edge_attr_all = graphs["edge_attr"]
    atom_ptr = graphs["atom_ptr"]
    edge_ptr = graphs["edge_ptr"]

    def collate(mol_ids):
        atom_chunks, src_chunks, dst_chunks, rev_chunks, eattr_chunks, b_idx = [], [], [], [], [], []
        a_off, e_off = 0, 0
        for b, mid in enumerate(mol_ids):
            a0, a1 = int(atom_ptr[mid]), int(atom_ptr[mid + 1])
            e0, e1 = int(edge_ptr[mid]), int(edge_ptr[mid + 1])
            na = a1 - a0
            ne = e1 - e0
            atom_chunks.append(atom_x_all[a0:a1])
            b_idx.append(np.full(na, b, dtype=np.int64))
            if ne > 0:
                src_chunks.append(edge_src_all[e0:e1] + a_off)
                dst_chunks.append(edge_dst_all[e0:e1] + a_off)
                rev_chunks.append(rev_edge_all[e0:e1] + e_off)
                eattr_chunks.append(edge_attr_all[e0:e1])
            a_off += na
            e_off += ne

        ids_np = np.asarray(mol_ids, dtype=np.int64)
        fp_part = np.log1p(X_fp[ids_np].astype(np.float32))
        tab_np = np.concatenate([fp_part, X_desc_norm[ids_np]], axis=1)

        atom_t = torch.from_numpy(np.concatenate(atom_chunks, axis=0).astype(np.float32))
        atom_t[:, -1] *= (1.0 / 100.0)  # scale mass feature
        batch_t = torch.from_numpy(np.concatenate(b_idx, axis=0))
        if src_chunks:
            esrc_t = torch.from_numpy(np.concatenate(src_chunks, axis=0).astype(np.int64))
            edst_t = torch.from_numpy(np.concatenate(dst_chunks, axis=0).astype(np.int64))
            erev_t = torch.from_numpy(np.concatenate(rev_chunks, axis=0).astype(np.int64))
            eattr_t = torch.from_numpy(np.concatenate(eattr_chunks, axis=0).astype(np.float32))
        else:
            esrc_t = torch.zeros(0, dtype=torch.int64)
            edst_t = torch.zeros(0, dtype=torch.int64)
            erev_t = torch.zeros(0, dtype=torch.int64)
            eattr_t = torch.zeros((0, 12), dtype=torch.float32)

        return (
            atom_t, esrc_t, edst_t, erev_t, eattr_t, batch_t, len(mol_ids),
            torch.from_numpy(tab_np),
            torch.from_numpy(Y_norm[ids_np]),
            ids_np,
        )
    return collate

@torch.no_grad()
def evaluate(model, loader, y_mean, y_std, Y_raw_val, val_indices, device):
    model.eval()
    preds = np.zeros((len(val_indices), 58), dtype=np.float32)
    pos = 0
    for atom_t, esrc_t, edst_t, erev_t, eattr_t, batch_t, n_mols, tab_t, _, _ in loader:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(
                atom_t.to(device, non_blocking=True),
                esrc_t.to(device, non_blocking=True),
                edst_t.to(device, non_blocking=True),
                erev_t.to(device, non_blocking=True),
                eattr_t.to(device, non_blocking=True),
                batch_t.to(device, non_blocking=True),
                n_mols,
                tab_t.to(device, non_blocking=True),
            )
        p = out.float().cpu().numpy() * y_std + y_mean
        preds[pos:pos + n_mols] = p
        pos += n_mols

    per_target_rmses = []
    sq_sum, cnt_sum = 0.0, 0
    for j in range(58):
        col = Y_raw_val[:, j]
        m = ~np.isnan(col)
        diff = preds[m, j] - col[m]
        per_target_rmses.append(float(np.sqrt(np.mean(diff * diff))))
        sq_sum += float(np.sum(diff * diff))
        cnt_sum += int(np.sum(m))
    return float(np.mean(per_target_rmses)), float(np.sqrt(sq_sum / cnt_sum)), preds

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.1e-3)
    ap.add_argument("--seed", type=int, default=500)
    args = ap.parse_args()

    seed = args.seed + args.fold
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    X_fp = np.load(os.path.join(CACHE, "X_fp.npy"), mmap_mode="r")
    X_desc = np.nan_to_num(np.load(os.path.join(CACHE, "X_desc.npy")).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    Y_raw = np.load(os.path.join(CACHE, "Y_targets.npy")).astype(np.float32)
    folds = np.load(os.path.join(CACHE, "scaffold_folds.npy"))
    graphs_npz = np.load(os.path.join(CACHE, "hybrid_graphs_v5.npz"))
    graphs = {k: graphs_npz[k] for k in graphs_npz.files}

    tr_idx = np.where(folds != args.fold)[0]
    va_idx = np.where(folds == args.fold)[0]

    desc_mean = X_desc[tr_idx].mean(axis=0, keepdims=True)
    desc_std = X_desc[tr_idx].std(axis=0, keepdims=True)
    desc_std = np.where(desc_std < 1e-6, 1.0, desc_std)
    X_desc_norm = ((X_desc - desc_mean) / desc_std).clip(-10.0, 10.0).astype(np.float32)

    y_mean = np.nanmean(Y_raw[tr_idx], axis=0, keepdims=True).astype(np.float32)
    y_std = np.nanstd(Y_raw[tr_idx], axis=0, keepdims=True).astype(np.float32)
    y_std = np.where(y_std < 1e-6, 1.0, y_std)
    Y_norm = ((Y_raw - y_mean) / y_std).astype(np.float32)

    collate_fn = make_collate(graphs, X_fp, X_desc_norm, Y_norm)
    tr_loader = DataLoader(HybridDataset(tr_idx), batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate_fn)
    va_loader = DataLoader(HybridDataset(va_idx), batch_size=512, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn)

    model = HybridFusionDMPNN(tab_fdim=X_fp.shape[1] + X_desc.shape[1]).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.2e-4)
    total_steps = args.epochs * len(tr_loader)
    warmup_steps = 2 * len(tr_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(f"Training HybridFusionDMPNN on {device} | val_fold={args.fold} tr={len(tr_idx)} va={len(va_idx)} | load_t={time.time()-t0:.1f}s", flush=True)
    best_mean_rmse = 999.0
    Y_raw_val = Y_raw[va_idx]
    step_num = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, loss_cnt = 0.0, 0
        for atom_t, esrc_t, edst_t, erev_t, eattr_t, batch_t, n_mols, tab_t, y_t, _ in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            y_dev = y_t.to(device, non_blocking=True)
            mask = ~torch.isnan(y_dev)
            y_clean = torch.where(mask, y_dev, torch.zeros_like(y_dev))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(
                    atom_t.to(device, non_blocking=True),
                    esrc_t.to(device, non_blocking=True),
                    edst_t.to(device, non_blocking=True),
                    erev_t.to(device, non_blocking=True),
                    eattr_t.to(device, non_blocking=True),
                    batch_t.to(device, non_blocking=True),
                    n_mols,
                    tab_t.to(device, non_blocking=True),
                )
                diff = (pred - y_clean)[mask]
                loss = 0.7 * (diff * diff).mean() + 0.3 * F.smooth_l1_loss(pred[mask], y_clean[mask], beta=0.5)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            step_num += 1

            decay = min(0.996, (1.0 + step_num) / (10.0 + step_num))
            with torch.no_grad():
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(decay).add_(p_cur, alpha=1.0 - decay)

            loss_sum += float(loss.item()) * n_mols
            loss_cnt += n_mols

        if epoch >= 4 or epoch == 1:
            eval_mdl = ema_model if epoch >= 6 else model
            mean_t_rmse, pooled_rmse, va_preds = evaluate(eval_mdl, va_loader, y_mean, y_std, Y_raw_val, va_idx, device)
            cur_lr = optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch:02d}/{args.epochs} | loss={loss_sum/loss_cnt:.5f} | val_target_rmse={mean_t_rmse:.5f} | val_pooled_rmse={pooled_rmse:.5f} | lr={cur_lr:.2e} | t={time.time()-t0:.1f}s", flush=True)
            if mean_t_rmse < best_mean_rmse:
                best_mean_rmse = mean_t_rmse
                os.makedirs(CKPT_DIR, exist_ok=True)
                sd = {k: v.detach().float().contiguous().cpu() for k, v in eval_mdl.state_dict().items()}
                sd["_desc_mean"] = torch.from_numpy(desc_mean.squeeze(0))
                sd["_desc_std"] = torch.from_numpy(desc_std.squeeze(0))
                sd["_y_mean"] = torch.from_numpy(y_mean.squeeze(0))
                sd["_y_std"] = torch.from_numpy(y_std.squeeze(0))
                ckpt_path = os.path.join(CKPT_DIR, f"hybrid_v5_fold{args.fold}.safetensors")
                save_file(sd, ckpt_path)
                np.save(os.path.join(CKPT_DIR, f"oof_hybrid_v5_fold{args.fold}.npy"), va_preds)

    print(f"Finished fold {args.fold} | best_val_target_rmse={best_mean_rmse:.5f} in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
