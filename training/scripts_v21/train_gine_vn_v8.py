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
    def __init__(self, dim, hidden_dim, dropout=0.16):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.w12 = nn.Linear(dim, hidden_dim * 2)
        self.w3 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        h = self.norm(x)
        u, v = self.w12(h).chunk(2, dim=-1)
        return x + self.drop(self.w3(F.silu(u) * v))

class GINEVirtualNodeFusion(nn.Module):
    def __init__(self, atom_fdim=47, bond_fdim=12, tab_fdim=6385, g_hidden=448, g_depth=5, t_hidden=768, out_dim=58, dropout=0.16):
        super().__init__()
        self.g_hidden = g_hidden
        self.node_enc = nn.Sequential(nn.Linear(atom_fdim, g_hidden), nn.SiLU(), nn.LayerNorm(g_hidden))
        self.edge_enc = nn.Sequential(nn.Linear(bond_fdim, g_hidden), nn.SiLU(), nn.LayerNorm(g_hidden))
        self.eps = nn.ParameterList([nn.Parameter(torch.zeros(1)) for _ in range(g_depth)])
        self.node_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(g_hidden, g_hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(g_hidden, g_hidden))
            for _ in range(g_depth)
        ])
        self.node_norms = nn.ModuleList([nn.LayerNorm(g_hidden) for _ in range(g_depth)])
        self.vn_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(g_hidden, g_hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(g_hidden, g_hidden), nn.LayerNorm(g_hidden))
            for _ in range(g_depth)
        ])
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
        attn_pools = []
        for c in range(4):
            ap = torch.zeros(num_mols, self.g_hidden, device=h.device, dtype=h.dtype)
            ap.index_add_(0, batch_idx, h * alpha[:, c:c+1])
            attn_pools.append(ap)

        g_vec = self.graph_proj(torch.cat([mean_pool, scaled_sum, vn] + attn_pools, dim=-1))
        t_vec = self.tab_in(x_tab)
        for blk in self.tab_blocks:
            t_vec = blk(t_vec)
        gamma, beta = self.film(t_vec).chunk(2, dim=-1)
        g_mod = g_vec * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta
        return self.head(self.fusion(torch.cat([g_mod, t_vec], dim=-1)))

class IdDS(Dataset):
    def __init__(self, idx): self.idx = np.asarray(idx, dtype=np.int64)
    def __len__(self): return len(self.idx)
    def __getitem__(self, i): return int(self.idx[i])

def make_collate(graphs, X_fp, X_desc_norm, Y_norm):
    ax, es, ed, ea, ap, ep = (
        graphs["atom_x"], graphs["edge_src"], graphs["edge_dst"],
        graphs["edge_attr"], graphs["atom_ptr"], graphs["edge_ptr"]
    )
    def collate(mol_ids):
        ac, sc, dc, ec, bi = [], [], [], [], []
        ao = 0
        for b, mid in enumerate(mol_ids):
            a0, a1 = int(ap[mid]), int(ap[mid+1])
            e0, e1 = int(ep[mid]), int(ep[mid+1])
            na, ne = a1 - a0, e1 - e0
            ac.append(ax[a0:a1]); bi.append(np.full(na, b, dtype=np.int64))
            if ne > 0:
                sc.append(es[e0:e1] + ao); dc.append(ed[e0:e1] + ao); ec.append(ea[e0:e1])
            ao += na
        ids = np.asarray(mol_ids, dtype=np.int64)
        tab = np.concatenate([np.log1p(X_fp[ids].astype(np.float32)), X_desc_norm[ids]], axis=1)
        at = torch.from_numpy(np.concatenate(ac, axis=0).astype(np.float32)); at[:, -1] *= 0.01
        bt = torch.from_numpy(np.concatenate(bi, axis=0))
        if sc:
            est = torch.from_numpy(np.concatenate(sc, axis=0).astype(np.int64))
            edt = torch.from_numpy(np.concatenate(dc, axis=0).astype(np.int64))
            eat = torch.from_numpy(np.concatenate(ec, axis=0).astype(np.float32))
        else:
            est = edt = torch.zeros(0, dtype=torch.int64)
            eat = torch.zeros((0, 12), dtype=torch.float32)
        return at, est, edt, eat, bt, len(mol_ids), torch.from_numpy(tab), torch.from_numpy(Y_norm[ids])
    return collate

@torch.no_grad()
def evaluate(model, loader, y_mean, y_std, Y_raw_val, device):
    model.eval()
    preds = np.zeros((len(Y_raw_val), 58), dtype=np.float32)
    pos = 0
    for at, est, edt, eat, bt, nm, tab, _ in loader:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(at.to(device, non_blocking=True), est.to(device, non_blocking=True),
                        edt.to(device, non_blocking=True), eat.to(device, non_blocking=True),
                        bt.to(device, non_blocking=True), nm, tab.to(device, non_blocking=True))
        preds[pos:pos+nm] = out.float().cpu().numpy() * y_std + y_mean
        pos += nm
    return float(np.mean([np.sqrt(np.mean((preds[~np.isnan(Y_raw_val[:,j]), j] - Y_raw_val[~np.isnan(Y_raw_val[:,j]), j])**2)) for j in range(58)])), preds

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)  # -1 means full data
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=800)
    args = ap.parse_args()

    seed = args.seed + max(args.fold, 0) * 13
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda")
    t0 = time.time()

    X_fp = np.load(os.path.join(CACHE, "X_fp.npy"), mmap_mode="r")
    X_desc = np.nan_to_num(np.load(os.path.join(CACHE, "X_desc.npy")).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    Y_raw = np.load(os.path.join(CACHE, "Y_targets.npy")).astype(np.float32)
    folds = np.load(os.path.join(CACHE, "scaffold_folds.npy"))
    gnpz = np.load(os.path.join(CACHE, "hybrid_graphs_v5.npz"))
    graphs = {k: gnpz[k] for k in gnpz.files}

    if args.fold >= 0:
        tr_idx = np.where(folds != args.fold)[0]
        va_idx = np.where(folds == args.fold)[0]
    else:
        tr_idx = np.arange(len(Y_raw), dtype=np.int64)
        va_idx = None

    dm = X_desc[tr_idx].mean(0, keepdims=True)
    ds = np.where(X_desc[tr_idx].std(0, keepdims=True) < 1e-6, 1.0, X_desc[tr_idx].std(0, keepdims=True))
    X_desc_norm = ((X_desc - dm) / ds).clip(-10.0, 10.0).astype(np.float32)
    ym = np.nanmean(Y_raw[tr_idx], axis=0, keepdims=True).astype(np.float32)
    ys = np.where(np.nanstd(Y_raw[tr_idx], axis=0, keepdims=True) < 1e-6, 1.0, np.nanstd(Y_raw[tr_idx], axis=0, keepdims=True)).astype(np.float32)
    Y_norm = ((Y_raw - ym) / ys).astype(np.float32)

    cf = make_collate(graphs, X_fp, X_desc_norm, Y_norm)
    tr_loader = DataLoader(IdDS(tr_idx), batch_size=256, shuffle=True, num_workers=2, pin_memory=True, collate_fn=cf)
    va_loader = DataLoader(IdDS(va_idx), batch_size=512, shuffle=False, num_workers=2, pin_memory=True, collate_fn=cf) if va_idx is not None else None

    model = GINEVirtualNodeFusion(tab_fdim=X_fp.shape[1] + X_desc.shape[1]).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=1.05e-3, weight_decay=1.5e-4)
    tot = args.epochs * len(tr_loader)
    warm = 2 * len(tr_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s+1)/warm if s < warm else 0.01 + 0.99*0.5*(1+math.cos(math.pi*(s-warm)/max(1,tot-warm))))

    best_rmse = 999.0
    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        lsum, lcnt = 0.0, 0
        for at, est, edt, eat, bt, nm, tab, yt in tr_loader:
            opt.zero_grad(set_to_none=True)
            yd = yt.to(device, non_blocking=True)
            m = ~torch.isnan(yd)
            yc = torch.where(m, yd, torch.zeros_like(yd))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(at.to(device, non_blocking=True), est.to(device, non_blocking=True),
                             edt.to(device, non_blocking=True), eat.to(device, non_blocking=True),
                             bt.to(device, non_blocking=True), nm, tab.to(device, non_blocking=True))
                diff = (pred - yc)[m]
                loss = 0.75 * (diff * diff).mean() + 0.25 * F.smooth_l1_loss(pred[m], yc[m], beta=0.5)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sched.step(); step += 1
            dec = min(0.996, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pe, pc in zip(ema.parameters(), model.parameters()):
                    pe.mul_(dec).add_(pc, alpha=1.0 - dec)
            lsum += float(loss.item()) * nm; lcnt += nm

        if va_loader is not None and ep >= 5:
            mdl_ev = ema if ep >= 7 else model
            vr, vp = evaluate(mdl_ev, va_loader, ym, ys, Y_raw[va_idx], device)
            lr_now = opt.param_groups[0]['lr']
            print(f"GINE-VN f{args.fold} Ep {ep:02d}/{args.epochs} | loss={lsum/lcnt:.5f} | val_rmse={vr:.5f} | lr={lr_now:.2e} | t={time.time()-t0:.1f}s", flush=True)
            if vr < best_rmse:
                best_rmse = vr
                sd = {k: v.detach().float().contiguous().cpu() for k, v in mdl_ev.state_dict().items()}
                sd["_desc_mean"] = torch.from_numpy(dm.squeeze(0)); sd["_desc_std"] = torch.from_numpy(ds.squeeze(0))
                sd["_y_mean"] = torch.from_numpy(ym.squeeze(0)); sd["_y_std"] = torch.from_numpy(ys.squeeze(0))
                save_file(sd, os.path.join(CKPT_DIR, f"gine_vn_v8_fold{args.fold}.safetensors"))
                np.save(os.path.join(CKPT_DIR, f"oof_gine_vn_v8_fold{args.fold}.npy"), vp)
        elif va_loader is None:
            print(f"GINE-VN FULL Ep {ep:02d}/{args.epochs} | loss={lsum/lcnt:.5f} | t={time.time()-t0:.1f}s", flush=True)

    if va_loader is None:
        sd = {k: v.detach().float().contiguous().cpu() for k, v in ema.state_dict().items()}
        sd["_desc_mean"] = torch.from_numpy(dm.squeeze(0)); sd["_desc_std"] = torch.from_numpy(ds.squeeze(0))
        sd["_y_mean"] = torch.from_numpy(ym.squeeze(0)); sd["_y_std"] = torch.from_numpy(ys.squeeze(0))
        save_file(sd, os.path.join(CKPT_DIR, f"gine_vn_v8_full_s{args.seed}.safetensors"))
        print(f"Saved gine_vn_v8_full_s{args.seed}.safetensors in {time.time()-t0:.1f}s", flush=True)
    else:
        print(f"Finished GINE-VN fold={args.fold} | best_val_rmse={best_rmse:.5f} in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
