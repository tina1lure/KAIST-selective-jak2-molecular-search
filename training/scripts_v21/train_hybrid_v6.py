from pathlib import Path
import os, math, time, copy, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from safetensors.torch import save_file

CACHE = os.environ.get("AICHEM_CACHE_DIR", str(Path(__file__).resolve().parents[2] / "cache"))
CKPT_DIR = str(Path(__file__).resolve().parents[2] / "artifacts")

class SwiGLUBlock(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.22):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.w12 = nn.Linear(dim, hidden_dim * 2)
        self.w3 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        h = self.norm(x)
        u, v = self.w12(h).chunk(2, dim=-1)
        return x + self.drop(self.w3(F.silu(u) * v))

class HybridFusionV6(nn.Module):
    def __init__(self, atom_fdim=47, bond_fdim=12, tab_fdim=6385, g_hidden=640, g_depth=6, t_hidden=1024, out_dim=58, dropout=0.22):
        super().__init__()
        self.g_hidden = g_hidden
        self.edge_init = nn.Linear(atom_fdim + bond_fdim, g_hidden)
        self.mp_layers = nn.ModuleList([nn.Linear(g_hidden, g_hidden) for _ in range(g_depth)])
        self.mp_norms = nn.ModuleList([nn.LayerNorm(g_hidden) for _ in range(g_depth)])
        self.node_out = nn.Sequential(
            nn.Linear(atom_fdim + g_hidden, g_hidden),
            nn.SiLU(),
            nn.LayerNorm(g_hidden),
            nn.Dropout(dropout * 0.5),
        )
        self.attn_gate = nn.Linear(g_hidden, 4)

        self.tab_in = nn.Sequential(
            nn.Dropout(0.08),
            nn.Linear(tab_fdim, t_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.tab_blocks = nn.ModuleList([
            SwiGLUBlock(t_hidden, int(t_hidden * 1.5), dropout=dropout) for _ in range(3)
        ])

        self.graph_compress = nn.Sequential(
            nn.Linear(g_hidden * 6, t_hidden),
            nn.SiLU(),
            nn.LayerNorm(t_hidden),
            nn.Dropout(dropout * 0.5),
        )
        self.film = nn.Linear(t_hidden, t_hidden * 2)
        self.fusion_blocks = nn.ModuleList([
            SwiGLUBlock(t_hidden * 2, t_hidden * 2, dropout=dropout) for _ in range(2)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(t_hidden * 2),
            nn.Linear(t_hidden * 2, out_dim),
        )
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
        fused = torch.cat([g_mod, t_vec], dim=-1)
        for blk in self.fusion_blocks:
            fused = blk(fused)
        return self.head(fused)

class IdDataset(Dataset):
    def __init__(self, idx): self.idx = np.asarray(idx, dtype=np.int64)
    def __len__(self): return len(self.idx)
    def __getitem__(self, i): return int(self.idx[i])

def make_collate(graphs, X_fp, X_desc_norm, Y_norm):
    ax, es, ed, re_, ea, ap, ep = (
        graphs["atom_x"], graphs["edge_src"], graphs["edge_dst"],
        graphs["rev_edge"], graphs["edge_attr"], graphs["atom_ptr"], graphs["edge_ptr"]
    )
    def collate(mol_ids):
        ac, sc, dc, rc, ec, bi = [], [], [], [], [], []
        ao, eo = 0, 0
        for b, mid in enumerate(mol_ids):
            a0, a1 = int(ap[mid]), int(ap[mid+1])
            e0, e1 = int(ep[mid]), int(ep[mid+1])
            na, ne = a1 - a0, e1 - e0
            ac.append(ax[a0:a1]); bi.append(np.full(na, b, dtype=np.int64))
            if ne > 0:
                sc.append(es[e0:e1] + ao); dc.append(ed[e0:e1] + ao)
                rc.append(re_[e0:e1] + eo); ec.append(ea[e0:e1])
            ao += na; eo += ne
        ids = np.asarray(mol_ids, dtype=np.int64)
        tab = np.concatenate([np.log1p(X_fp[ids].astype(np.float32)), X_desc_norm[ids]], axis=1)
        at = torch.from_numpy(np.concatenate(ac, axis=0).astype(np.float32))
        at[:, -1] *= 0.01
        bt = torch.from_numpy(np.concatenate(bi, axis=0))
        if sc:
            est = torch.from_numpy(np.concatenate(sc, axis=0).astype(np.int64))
            edt = torch.from_numpy(np.concatenate(dc, axis=0).astype(np.int64))
            ert = torch.from_numpy(np.concatenate(rc, axis=0).astype(np.int64))
            eat = torch.from_numpy(np.concatenate(ec, axis=0).astype(np.float32))
        else:
            est = edt = ert = torch.zeros(0, dtype=torch.int64)
            eat = torch.zeros((0, 12), dtype=torch.float32)
        return at, est, edt, ert, eat, bt, len(mol_ids), torch.from_numpy(tab), torch.from_numpy(Y_norm[ids])
    return collate

@torch.no_grad()
def evaluate(model, loader, y_mean, y_std, Y_raw_val, device):
    model.eval()
    preds = np.zeros((len(Y_raw_val), 58), dtype=np.float32)
    pos = 0
    for at, est, edt, ert, eat, bt, nm, tab, _ in loader:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(
                at.to(device, non_blocking=True), est.to(device, non_blocking=True),
                edt.to(device, non_blocking=True), ert.to(device, non_blocking=True),
                eat.to(device, non_blocking=True), bt.to(device, non_blocking=True),
                nm, tab.to(device, non_blocking=True)
            )
        preds[pos:pos+nm] = out.float().cpu().numpy() * y_std + y_mean
        pos += nm
    rmses = []
    for j in range(58):
        col = Y_raw_val[:, j]
        m = ~np.isnan(col)
        rmses.append(float(np.sqrt(np.mean((preds[m, j] - col[m]) ** 2))))
    return float(np.mean(rmses)), preds

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=9.5e-4)
    ap.add_argument("--seed", type=int, default=600)
    args = ap.parse_args()

    seed = args.seed + args.fold * 17
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda")
    t0 = time.time()

    X_fp = np.load(os.path.join(CACHE, "X_fp.npy"), mmap_mode="r")
    X_desc = np.nan_to_num(np.load(os.path.join(CACHE, "X_desc.npy")).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    Y_raw = np.load(os.path.join(CACHE, "Y_targets.npy")).astype(np.float32)
    folds = np.load(os.path.join(CACHE, "scaffold_folds.npy"))
    gnpz = np.load(os.path.join(CACHE, "hybrid_graphs_v5.npz"))
    graphs = {k: gnpz[k] for k in gnpz.files}

    tr_idx = np.where(folds != args.fold)[0]
    va_idx = np.where(folds == args.fold)[0]
    desc_mean = X_desc[tr_idx].mean(axis=0, keepdims=True)
    desc_std = np.where(X_desc[tr_idx].std(axis=0, keepdims=True) < 1e-6, 1.0, X_desc[tr_idx].std(axis=0, keepdims=True))
    X_desc_norm = ((X_desc - desc_mean) / desc_std).clip(-10.0, 10.0).astype(np.float32)
    y_mean = np.nanmean(Y_raw[tr_idx], axis=0, keepdims=True).astype(np.float32)
    y_std = np.where(np.nanstd(Y_raw[tr_idx], axis=0, keepdims=True) < 1e-6, 1.0, np.nanstd(Y_raw[tr_idx], axis=0, keepdims=True)).astype(np.float32)
    Y_norm = ((Y_raw - y_mean) / y_std).astype(np.float32)

    cf = make_collate(graphs, X_fp, X_desc_norm, Y_norm)
    tr_loader = DataLoader(IdDataset(tr_idx), batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, collate_fn=cf)
    va_loader = DataLoader(IdDataset(va_idx), batch_size=512, shuffle=False, num_workers=2, pin_memory=True, collate_fn=cf)

    model = HybridFusionV6(tab_fdim=X_fp.shape[1] + X_desc.shape[1], g_hidden=640, g_depth=6, t_hidden=1024, dropout=0.22).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters(): p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3.5e-4)
    total_steps = args.epochs * len(tr_loader)
    warmup = 2 * len(tr_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s+1)/warmup if s < warmup else 0.01 + 0.99*0.5*(1+math.cos(math.pi*(s-warmup)/max(1,total_steps-warmup))))

    print(f"Training HybridFusionV6 fold={args.fold} on {device} | load={time.time()-t0:.1f}s", flush=True)
    best_rmse = 999.0
    Y_val = Y_raw[va_idx]
    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        lsum, lcnt = 0.0, 0
        for at, est, edt, ert, eat, bt, nm, tab, yt in tr_loader:
            opt.zero_grad(set_to_none=True)
            yd = yt.to(device, non_blocking=True)
            m = ~torch.isnan(yd)
            yc = torch.where(m, yd, torch.zeros_like(yd))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(
                    at.to(device, non_blocking=True), est.to(device, non_blocking=True),
                    edt.to(device, non_blocking=True), ert.to(device, non_blocking=True),
                    eat.to(device, non_blocking=True), bt.to(device, non_blocking=True),
                    nm, tab.to(device, non_blocking=True)
                )
                diff = (pred - yc)[m]
                loss = 0.85 * (diff * diff).mean() + 0.15 * F.smooth_l1_loss(pred[m], yc[m], beta=0.6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step(); sched.step(); step += 1
            decay = min(0.996, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pe, pc in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(decay).add_(pc, alpha=1.0 - decay)
            lsum += float(loss.item()) * nm; lcnt += nm

        if ep >= 5:
            mdl_ev = ema_model if ep >= 7 else model
            v_rmse, v_preds = evaluate(mdl_ev, va_loader, y_mean, y_std, Y_val, device)
            print(f"Epoch {ep:02d}/{args.epochs} | loss={lsum/lcnt:.5f} | val_rmse={v_rmse:.5f} | lr={opt.param_groups[0]['lr']:.2e} | t={time.time()-t0:.1f}s", flush=True)
            if v_rmse < best_rmse:
                best_rmse = v_rmse
                sd = {k: v.detach().float().contiguous().cpu() for k, v in mdl_ev.state_dict().items()}
                sd["_desc_mean"] = torch.from_numpy(desc_mean.squeeze(0))
                sd["_desc_std"] = torch.from_numpy(desc_std.squeeze(0))
                sd["_y_mean"] = torch.from_numpy(y_mean.squeeze(0))
                sd["_y_std"] = torch.from_numpy(y_std.squeeze(0))
                save_file(sd, os.path.join(CKPT_DIR, f"hybrid_v6_fold{args.fold}.safetensors"))
                np.save(os.path.join(CKPT_DIR, f"oof_hybrid_v6_fold{args.fold}.npy"), v_preds)
    print(f"Finished hybrid_v6 fold={args.fold} | best_val_rmse={best_rmse:.5f} in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
