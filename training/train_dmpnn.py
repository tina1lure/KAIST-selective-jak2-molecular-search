"""Train Pure-PyTorch Directed MPNN (D-MPNN) on DOCKSTRING with AMP + EMA."""
from __future__ import annotations
import os
import argparse
import copy
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from safetensors.torch import save_file

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / 'code'))
from mol_features import FP_DIM, DESC_DIM
from mol_graph import ATOM_FDIM, BOND_FDIM, smiles_to_graph, collate_graphs
from models import DMPNN

CACHE_DIR = Path(os.environ.get('AICHEM_CACHE_DIR', str(Path(__file__).resolve().parents[1] / 'cache')))


def per_target_rmse(pred: np.ndarray, true: np.ndarray) -> float:
    mask = np.isfinite(true)
    sq = np.where(mask, (pred - np.where(mask, true, 0.0)) ** 2, 0.0)
    counts = mask.sum(axis=0).clip(min=1)
    rmses = np.sqrt(sq.sum(axis=0) / counts)
    return float(rmses.mean())


class GraphDataset(Dataset):
    def __init__(self, smiles, desc, y_norm=None, y_mask=None):
        self.smiles = smiles
        self.desc = desc
        self.y_norm = y_norm
        self.y_mask = y_mask

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        g = smiles_to_graph(self.smiles[idx])
        d = self.desc[idx]
        if self.y_norm is not None:
            return g, d, self.y_norm[idx], self.y_mask[idx]
        return g, d


def make_collate(has_y: bool):
    def _fn(batch):
        graphs = [b[0] for b in batch]
        descs = torch.from_numpy(np.stack([b[1] for b in batch], axis=0))
        cg = collate_graphs(graphs)
        if has_y:
            yn = torch.from_numpy(np.stack([b[2] for b in batch], axis=0))
            ym = torch.from_numpy(np.stack([b[3] for b in batch], axis=0))
            return cg, descs, yn, ym
        return cg, descs
    return _fn


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--val-fold', type=int, default=0, help='-1 for full data training')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--hidden', type=int, default=512)
    p.add_argument('--depth', type=int, default=5)
    p.add_argument('--dropout', type=float, default=0.10)
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1.2e-3)
    p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--out', type=str, required=True)
    args = p.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training DMPNN on {device} | val_fold={args.val_fold} seed={args.seed} hidden={args.hidden} depth={args.depth}', flush=True)

    smiles_all = (CACHE_DIR / 'smiles.txt').read_text(encoding='utf-8').splitlines()
    D_all = np.load(CACHE_DIR / 'X_desc.npy').astype(np.float32)
    Y = np.load(CACHE_DIR / 'Y_targets.npy')
    folds = np.load(CACHE_DIR / 'scaffold_folds.npy')

    if args.val_fold >= 0:
        tr_idx = np.where(folds != args.val_fold)[0]
        va_idx = np.where(folds == args.val_fold)[0]
    else:
        tr_idx = np.arange(len(smiles_all))
        va_idx = np.where(folds == 0)[0]

    desc_mean = D_all[tr_idx].mean(axis=0, dtype=np.float64).astype(np.float32)
    desc_std = D_all[tr_idx].std(axis=0, dtype=np.float64).astype(np.float32)
    desc_std[desc_std < 1e-6] = 1.0
    D_all = np.clip((D_all - desc_mean) / desc_std, -10.0, 10.0)

    y_tr = Y[tr_idx]
    y_mean = np.nanmean(y_tr, axis=0).astype(np.float32)
    y_std = np.nanstd(y_tr, axis=0).astype(np.float32)
    y_std[y_std < 1e-6] = 1.0

    Y_norm = (Y - y_mean) / y_std
    Y_mask = np.isfinite(Y).astype(np.float32)
    Y_norm = np.where(np.isfinite(Y_norm), Y_norm, 0.0).astype(np.float32)

    tr_ds = GraphDataset([smiles_all[i] for i in tr_idx], D_all[tr_idx], Y_norm[tr_idx], Y_mask[tr_idx])
    va_ds = GraphDataset([smiles_all[i] for i in va_idx], D_all[va_idx])
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=3,
                           pin_memory=True, collate_fn=make_collate(True), persistent_workers=True)
    va_loader = DataLoader(va_ds, batch_size=512, shuffle=False, num_workers=3,
                           pin_memory=True, collate_fn=make_collate(False), persistent_workers=True)

    model = DMPNN(ATOM_FDIM, BOND_FDIM, DESC_DIM, args.hidden, args.depth, Y.shape[1], args.dropout).to(device)
    ema_model = copy.deepcopy(model)
    ema_decay = 0.995

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    best_rmse = 1e9
    best_state = None
    Y_va_raw = Y[va_idx]

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for (af, bf, src, dst, rev, mol_idx, nm), db, yb, mb in tr_loader:
            af = af.to(device, non_blocking=True); bf = bf.to(device, non_blocking=True)
            src = src.to(device, non_blocking=True); dst = dst.to(device, non_blocking=True)
            rev = rev.to(device, non_blocking=True); mol_idx = mol_idx.to(device, non_blocking=True)
            db = db.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True); mb = mb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, enabled=(device.type == 'cuda')):
                pred = model(af, bf, src, dst, rev, mol_idx, nm, db)
                diff = (pred - yb) * mb
                loss = (diff * diff).sum() / mb.sum().clamp(min=1.0)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            total_loss += float(loss.item())
            steps += 1
            with torch.no_grad():
                for ep, p_cur in zip(ema_model.parameters(), model.parameters()):
                    ep.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)
        sched.step()

        if epoch % 5 == 0 or epoch == args.epochs:
            ema_model.eval()
            preds = []
            with torch.no_grad():
                for (af, bf, src, dst, rev, mol_idx, nm), db in va_loader:
                    af = af.to(device, non_blocking=True); bf = bf.to(device, non_blocking=True)
                    src = src.to(device, non_blocking=True); dst = dst.to(device, non_blocking=True)
                    rev = rev.to(device, non_blocking=True); mol_idx = mol_idx.to(device, non_blocking=True)
                    db = db.to(device, non_blocking=True)
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, enabled=(device.type == 'cuda')):
                        pb = ema_model(af, bf, src, dst, rev, mol_idx, nm, db).float().cpu().numpy()
                    preds.append(pb * y_std + y_mean)
            preds = np.concatenate(preds, axis=0)
            rmse = per_target_rmse(preds, Y_va_raw)
            print(f'Epoch {epoch:02d}/{args.epochs} | loss={total_loss/steps:.5f} | val_rmse={rmse:.5f} | lr={sched.get_last_lr()[0]:.2e} | t={time.time()-t0:.1f}s', flush=True)
            if args.val_fold >= 0 and rmse < best_rmse:
                best_rmse = rmse
                best_state = {k: v.detach().cpu().to(torch.float16) for k, v in ema_model.state_dict().items()}
                np.save(Path(args.out).with_suffix('.val_preds.npy'), preds.astype(np.float32))

    if args.val_fold < 0 or best_state is None:
        best_state = {k: v.detach().cpu().to(torch.float16) for k, v in ema_model.state_dict().items()}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(best_state, str(out_path))
    meta = {
        'arch': 'DMPNN',
        'atom_dim': ATOM_FDIM,
        'bond_dim': BOND_FDIM,
        'desc_dim': DESC_DIM,
        'hidden': args.hidden,
        'depth': args.depth,
        'dropout': args.dropout,
        'out_dim': int(Y.shape[1]),
        'val_fold': args.val_fold,
        'seed': args.seed,
        'best_val_rmse': float(best_rmse) if args.val_fold >= 0 else None,
        'desc_mean': desc_mean.tolist(),
        'desc_std': desc_std.tolist(),
        'y_mean': y_mean.tolist(),
        'y_std': y_std.tolist(),
    }
    out_path.with_suffix('.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'Saved {out_path} (best_val_rmse={best_rmse:.5f}) in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
