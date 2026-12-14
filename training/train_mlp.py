"""Train Multi-Task SwiGLU ResNet-MLP on DOCKSTRING (compact uint8 fp + float32 desc) with AMP + EMA."""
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
from safetensors.torch import save_file

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / 'code'))
from mol_features import FP_DIM, TOTAL_DIM
from models import MultiTaskResNetMLP

CACHE_DIR = Path(os.environ.get('AICHEM_CACHE_DIR', str(Path(__file__).resolve().parents[1] / 'cache')))
COUNT_FP_DIM = 2048 + 2048 + 1024 + 1024  # 6144


def per_target_rmse(pred: np.ndarray, true: np.ndarray) -> float:
    mask = np.isfinite(true)
    sq = np.where(mask, (pred - np.where(mask, true, 0.0)) ** 2, 0.0)
    counts = mask.sum(axis=0).clip(min=1)
    rmses = np.sqrt(sq.sum(axis=0) / counts)
    return float(rmses.mean())


def make_batch(fp_u8: torch.Tensor, desc_f32: torch.Tensor, device: torch.device) -> torch.Tensor:
    fp = fp_u8.to(device, non_blocking=True).float()
    fp[:, :COUNT_FP_DIM].log1p_()
    desc = desc_f32.to(device, non_blocking=True)
    return torch.cat([fp, desc], dim=-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--val-fold', type=int, default=0, help='-1 for full data training')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--hidden', type=int, default=1280)
    p.add_argument('--blocks', type=int, default=4)
    p.add_argument('--dropout', type=float, default=0.15)
    p.add_argument('--epochs', type=int, default=35)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--lr', type=float, default=1.5e-3)
    p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--out', type=str, required=True)
    args = p.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training ResNetMLP on {device} | val_fold={args.val_fold} seed={args.seed} hidden={args.hidden}', flush=True)

    X_fp = np.load(CACHE_DIR / 'X_fp.npy')
    X_desc = np.load(CACHE_DIR / 'X_desc.npy')
    Y = np.load(CACHE_DIR / 'Y_targets.npy')
    folds = np.load(CACHE_DIR / 'scaffold_folds.npy')

    if args.val_fold >= 0:
        tr_idx = np.where(folds != args.val_fold)[0]
        va_idx = np.where(folds == args.val_fold)[0]
    else:
        tr_idx = np.arange(len(X_fp))
        va_idx = np.where(folds == 0)[0]

    desc_mean = X_desc[tr_idx].mean(axis=0, dtype=np.float64).astype(np.float32)
    desc_std = X_desc[tr_idx].std(axis=0, dtype=np.float64).astype(np.float32)
    desc_std[desc_std < 1e-6] = 1.0
    X_desc = np.clip((X_desc - desc_mean) / desc_std, -10.0, 10.0)

    y_tr = Y[tr_idx]
    y_mean = np.nanmean(y_tr, axis=0).astype(np.float32)
    y_std = np.nanstd(y_tr, axis=0).astype(np.float32)
    y_std[y_std < 1e-6] = 1.0

    Y_norm = (Y - y_mean) / y_std
    Y_mask = np.isfinite(Y).astype(np.float32)
    Y_norm = np.where(np.isfinite(Y_norm), Y_norm, 0.0).astype(np.float32)

    FP_tr = torch.from_numpy(X_fp[tr_idx])
    D_tr = torch.from_numpy(X_desc[tr_idx])
    Y_tr = torch.from_numpy(Y_norm[tr_idx])
    M_tr = torch.from_numpy(Y_mask[tr_idx])

    FP_va = torch.from_numpy(X_fp[va_idx])
    D_va = torch.from_numpy(X_desc[va_idx])
    Y_va_raw = Y[va_idx]

    model = MultiTaskResNetMLP(TOTAL_DIM, Y.shape[1], args.hidden, args.blocks, args.dropout).to(device)
    ema_model = copy.deepcopy(model)
    ema_decay = 0.995

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    best_rmse = 1e9
    best_state = None
    n_tr = len(tr_idx)
    rng = np.random.default_rng(args.seed)
    amp_dtype = torch.bfloat16 if (device.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(n_tr)
        total_loss = 0.0
        steps = 0
        for start in range(0, n_tr, args.batch_size):
            idx = perm[start:start + args.batch_size]
            xb = make_batch(FP_tr[idx], D_tr[idx], device)
            yb = Y_tr[idx].to(device, non_blocking=True)
            mb = M_tr[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(device.type == 'cuda')):
                pred = model(xb)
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

        if epoch % 2 == 0 or epoch == args.epochs:
            ema_model.eval()
            preds = []
            with torch.no_grad():
                for start in range(0, len(va_idx), 1024):
                    xb = make_batch(FP_va[start:start + 1024], D_va[start:start + 1024], device)
                    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(device.type == 'cuda')):
                        pb = ema_model(xb).float().cpu().numpy()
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
        'arch': 'MultiTaskResNetMLP',
        'in_dim': TOTAL_DIM,
        'out_dim': int(Y.shape[1]),
        'hidden': args.hidden,
        'blocks': args.blocks,
        'dropout': args.dropout,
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
