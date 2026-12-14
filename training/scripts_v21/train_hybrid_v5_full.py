from pathlib import Path
import os, math, time, copy, argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from safetensors.torch import save_file
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_hybrid_v5 import HybridFusionDMPNN, HybridDataset, make_collate

CACHE = os.environ.get("AICHEM_CACHE_DIR", str(Path(__file__).resolve().parents[2] / "cache"))
CKPT_DIR = str(Path(__file__).resolve().parents[2] / "artifacts")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--lr", type=float, default=1.05e-3)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda")
    t0 = time.time()

    X_fp = np.load(os.path.join(CACHE, "X_fp.npy"), mmap_mode="r")
    X_desc = np.nan_to_num(np.load(os.path.join(CACHE, "X_desc.npy")).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    Y_raw = np.load(os.path.join(CACHE, "Y_targets.npy")).astype(np.float32)
    gnpz = np.load(os.path.join(CACHE, "hybrid_graphs_v5.npz"))
    graphs = {k: gnpz[k] for k in gnpz.files}

    all_idx = np.arange(len(Y_raw), dtype=np.int64)
    desc_mean = X_desc.mean(axis=0, keepdims=True)
    desc_std = np.where(X_desc.std(axis=0, keepdims=True) < 1e-6, 1.0, X_desc.std(axis=0, keepdims=True))
    X_desc_norm = ((X_desc - desc_mean) / desc_std).clip(-10.0, 10.0).astype(np.float32)
    y_mean = np.nanmean(Y_raw, axis=0, keepdims=True).astype(np.float32)
    y_std = np.where(np.nanstd(Y_raw, axis=0, keepdims=True) < 1e-6, 1.0, np.nanstd(Y_raw, axis=0, keepdims=True)).astype(np.float32)
    Y_norm = ((Y_raw - y_mean) / y_std).astype(np.float32)

    cf = make_collate(graphs, X_fp, X_desc_norm, Y_norm)
    tr_loader = DataLoader(HybridDataset(all_idx), batch_size=256, shuffle=True, num_workers=2, pin_memory=True, collate_fn=cf)

    model = HybridFusionDMPNN(tab_fdim=X_fp.shape[1] + X_desc.shape[1]).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters(): p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.3e-4)
    total_steps = args.epochs * len(tr_loader)
    warmup = 2 * len(tr_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s+1)/warmup if s < warmup else 0.01 + 0.99*0.5*(1+math.cos(math.pi*(s-warmup)/max(1,total_steps-warmup))))

    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        lsum, lcnt = 0.0, 0
        for atom_t, esrc_t, edst_t, erev_t, eattr_t, batch_t, n_mols, tab_t, y_t, _ in tr_loader:
            opt.zero_grad(set_to_none=True)
            yd = y_t.to(device, non_blocking=True)
            m = ~torch.isnan(yd)
            yc = torch.where(m, yd, torch.zeros_like(yd))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(
                    atom_t.to(device, non_blocking=True), esrc_t.to(device, non_blocking=True),
                    edst_t.to(device, non_blocking=True), erev_t.to(device, non_blocking=True),
                    eattr_t.to(device, non_blocking=True), batch_t.to(device, non_blocking=True),
                    n_mols, tab_t.to(device, non_blocking=True)
                )
                diff = (pred - yc)[m]
                loss = 0.7 * (diff * diff).mean() + 0.3 * F.smooth_l1_loss(pred[m], yc[m], beta=0.5)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sched.step(); step += 1
            decay = min(0.996, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pe, pc in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(decay).add_(pc, alpha=1.0 - decay)
            lsum += float(loss.item()) * n_mols; lcnt += n_mols
        print(f"Full Epoch {ep:02d}/{args.epochs} | loss={lsum/lcnt:.5f} | t={time.time()-t0:.1f}s", flush=True)

    sd = {k: v.detach().float().contiguous().cpu() for k, v in ema_model.state_dict().items()}
    sd["_desc_mean"] = torch.from_numpy(desc_mean.squeeze(0))
    sd["_desc_std"] = torch.from_numpy(desc_std.squeeze(0))
    sd["_y_mean"] = torch.from_numpy(y_mean.squeeze(0))
    sd["_y_std"] = torch.from_numpy(y_std.squeeze(0))
    out_p = os.path.join(CKPT_DIR, f"hybrid_v5_full_s{args.seed}.safetensors")
    save_file(sd, out_p)
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
