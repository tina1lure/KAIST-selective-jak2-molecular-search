"""Evaluate & fit optimal New-Protein transfer model (58-fold LOPO CV on DOCKSTRING)."""
from __future__ import annotations
import os
import json
import sys
from pathlib import Path
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / 'code'))
from protein_features import seq_kmer_features

CACHE_DIR = Path(os.environ.get('AICHEM_CACHE_DIR', str(Path(__file__).resolve().parents[1] / 'cache')))


def l2_norm(M: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.maximum(n, 1e-8)


def rbf_kernel(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    # A, B should be L2 normalized -> sq dist = 2 - 2 A@B.T
    d2 = np.maximum(2.0 - 2.0 * (A @ B.T), 0.0)
    return np.exp(-gamma * d2)


def eval_lopo_kernel(Y_sub: np.ndarray, K: np.ndarray, reg: float, mode: str = 'centered'):
    """Exact Leave-One-Protein-Out RMSE across all 58 proteins."""
    T = K.shape[0]
    rmses = []
    for t in range(T):
        tr = [i for i in range(T) if i != t]
        K_tr = K[np.ix_(tr, tr)]
        k_te = K[t, tr]
        n = len(tr)
        if mode == 'centered':
            # Same form as centered Kriging / ordinary kriging: sum(w) = 1
            # pred = mean(y_tr) + k_te @ (K_tr + reg I)^-1 (y_tr - mean(y_tr))
            center = np.eye(n) - np.ones((n, n)) / n
            W_tr = np.linalg.solve(K_tr + reg * np.eye(n), center)
            w = np.ones(n) / n + k_te @ W_tr
        elif mode == 'simplex':
            # Softmax / Nadaraya-Watson style weights
            # K_tr already similarity
            w = np.maximum(k_te, 0.0)
            s = w.sum()
            w = w / s if s > 1e-8 else np.ones(n) / n
        else:
            # Standard Kernel Ridge
            w = k_te @ np.linalg.inv(K_tr + reg * np.eye(n))
        pred = Y_sub[:, tr] @ w
        true = Y_sub[:, t]
        mask = np.isfinite(true)
        rmse = float(np.sqrt(np.mean((pred[mask] - true[mask]) ** 2)))
        rmses.append(rmse)
    return float(np.mean(rmses)), rmses


def main():
    Y = np.load(CACHE_DIR / 'Y_targets.npy')
    meta = np.load(CACHE_DIR / 'meta.npz', allow_pickle=True)
    targets = meta['targets'].tolist()
    sequences = meta['sequences'].tolist()

    # Sample 4096 molecules deterministically for fast, exact LOPO evaluation
    rng = np.random.default_rng(42)
    valid_rows = np.where(np.all(np.isfinite(Y), axis=1))[0]
    sub_idx = rng.choice(valid_rows, size=min(4096, len(valid_rows)), replace=False)
    Y_sub = Y[sub_idx]

    # Build feature matrices
    F_kmer = l2_norm(np.stack([seq_kmer_features(s) for s in sequences]))
    K_kmer = F_kmer @ F_kmer.T

    e35 = np.load(CACHE_DIR / 'esm2_35m_target_embs.npz')
    F_35_last = l2_norm(e35['emb_last'])
    F_35_l4 = l2_norm(e35['emb_last4'])

    has_150 = (CACHE_DIR / 'esm2_150m_target_embs.npz').exists()
    if has_150:
        e150 = np.load(CACHE_DIR / 'esm2_150m_target_embs.npz')
        F_150_last = l2_norm(e150['emb_last'])
        F_150_l4 = l2_norm(e150['emb_last4'])

    print('=== 58-fold Leave-One-Protein-Out (LOPO) New-Protein RMSE ===', flush=True)
    best = (1e9, None)

    candidates = [
        ('kmer_linear', K_kmer),
        ('esm35_last_cos', F_35_last @ F_35_last.T),
        ('esm35_l4_cos', F_35_l4 @ F_35_l4.T),
        ('esm35_l4_rbf2', rbf_kernel(F_35_l4, F_35_l4, 2.0)),
        ('esm35_l4_rbf5', rbf_kernel(F_35_l4, F_35_l4, 5.0)),
        ('esm35_l4_rbf10', rbf_kernel(F_35_l4, F_35_l4, 10.0)),
        ('esm35_l4+kmer', 0.7 * rbf_kernel(F_35_l4, F_35_l4, 5.0) + 0.3 * K_kmer),
    ]
    if has_150:
        candidates.extend([
            ('esm150_last_cos', F_150_last @ F_150_last.T),
            ('esm150_l4_cos', F_150_l4 @ F_150_l4.T),
            ('esm150_l4_rbf2', rbf_kernel(F_150_l4, F_150_l4, 2.0)),
            ('esm150_l4_rbf5', rbf_kernel(F_150_l4, F_150_l4, 5.0)),
            ('esm150_l4_rbf10', rbf_kernel(F_150_l4, F_150_l4, 10.0)),
            ('esm150_l4_rbf20', rbf_kernel(F_150_l4, F_150_l4, 20.0)),
            ('esm150_l4+kmer_7_3', 0.7 * rbf_kernel(F_150_l4, F_150_l4, 8.0) + 0.3 * K_kmer),
            ('esm150_l4+kmer_5_5', 0.5 * rbf_kernel(F_150_l4, F_150_l4, 8.0) + 0.5 * K_kmer),
            ('esm150_last+kmer_7_3', 0.7 * rbf_kernel(F_150_last, F_150_last, 8.0) + 0.3 * K_kmer),
        ])

    for name, K in candidates:
        best_r = (1e9, None)
        for reg in [0.005, 0.01, 0.03, 0.1, 0.3, 1.0]:
            rmse, _ = eval_lopo_kernel(Y_sub, K, reg, mode='centered')
            if rmse < best_r[0]:
                best_r = (rmse, reg)
        print(f'  {name:24s} | best LOPO RMSE = {best_r[0]:.5f} (reg={best_r[1]})', flush=True)
        if best_r[0] < best[0]:
            best = (best_r[0], (name, best_r[1]))

    print(f'\n>>> WINNER: {best[1]} with LOPO RMSE = {best[0]:.5f}', flush=True)


if __name__ == '__main__':
    main()
