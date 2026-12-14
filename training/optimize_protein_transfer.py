"""Advanced 58-fold LOPO CV for New-Protein prediction: multi-kernel ESM-2 + k-mer + shrinkage."""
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
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-8)


def rbf(A, gamma):
    d2 = np.maximum(2.0 - 2.0 * (A @ A.T), 0.0)
    return np.exp(-gamma * d2)


def laplacian(A, gamma):
    d = np.sqrt(np.maximum(2.0 - 2.0 * (A @ A.T), 1e-12))
    return np.exp(-gamma * d)


def eval_lopo(Y_sub, K, reg, temp=None, blend_mean=0.0):
    T = K.shape[0]
    rmses = []
    for t in range(T):
        tr = [i for i in range(T) if i != t]
        K_tr = K[np.ix_(tr, tr)]
        k_te = K[t, tr]
        n = len(tr)
        if temp is not None:
            # Softmax attention over training proteins
            logits = k_te * temp
            logits -= logits.max()
            w = np.exp(logits)
            w /= w.sum()
        else:
            center = np.eye(n) - np.ones((n, n)) / n
            W_tr = np.linalg.solve(K_tr + reg * np.eye(n), center)
            w = np.ones(n) / n + k_te @ W_tr
        if blend_mean > 0.0:
            w = (1.0 - blend_mean) * w + blend_mean * (np.ones(n) / n)
        pred = Y_sub[:, tr] @ w
        true = Y_sub[:, t]
        rmses.append(float(np.sqrt(np.mean((pred - true) ** 2))))
    return float(np.mean(rmses))


def main():
    Y = np.load(CACHE_DIR / 'Y_targets.npy')
    meta = np.load(CACHE_DIR / 'meta.npz', allow_pickle=True)
    sequences = meta['sequences'].tolist()
    targets = meta['targets'].tolist()

    rng = np.random.default_rng(42)
    valid_rows = np.where(np.all(np.isfinite(Y), axis=1))[0]
    Y_sub = Y[rng.choice(valid_rows, size=4096, replace=False)]

    F_kmer = l2_norm(np.stack([seq_kmer_features(s) for s in sequences]))
    K_kmer = F_kmer @ F_kmer.T
    e35 = np.load(CACHE_DIR / 'esm2_35m_target_embs.npz')
    F35 = l2_norm(e35['emb_last4'])
    e150 = np.load(CACHE_DIR / 'esm2_150m_target_embs.npz')
    F150 = l2_norm(e150['emb_last4'])

    # Test centered embeddings (remove mean across 58 proteins!)
    F35_c = l2_norm(e35['emb_last4'] - e35['emb_last4'].mean(axis=0, keepdims=True))
    F150_c = l2_norm(e150['emb_last4'] - e150['emb_last4'].mean(axis=0, keepdims=True))

    best = (1e9, None)
    configs = [
        ('esm35_rbf', lambda g: rbf(F35, g)),
        ('esm35_lap', lambda g: laplacian(F35, g)),
        ('esm35c_rbf', lambda g: rbf(F35_c, g)),
        ('esm35c_lap', lambda g: laplacian(F35_c, g)),
        ('esm35c_cos', lambda g: F35_c @ F35_c.T),
        ('esm150c_rbf', lambda g: rbf(F150_c, g)),
        ('esm150c_lap', lambda g: laplacian(F150_c, g)),
        ('esm35c+150c_lap', lambda g: 0.5 * laplacian(F35_c, g) + 0.5 * laplacian(F150_c, g)),
        ('esm35c+kmer_lap', lambda g: 0.75 * laplacian(F35_c, g) + 0.25 * laplacian(F_kmer, g)),
    ]
    for name, fn in configs:
        b = (1e9, None)
        for g in [0.5, 1.0, 2.0, 4.0, 8.0]:
            K = fn(g)
            for reg in [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]:
                r = eval_lopo(Y_sub, K, reg)
                if r < b[0]:
                    b = (r, (g, reg))
        print(f'  {name:20s} | LOPO RMSE = {b[0]:.5f} | params={b[1]}', flush=True)
        if b[0] < best[0]:
            best = (b[0], (name, b[1]))
    print(f'>>> BEST KERNEL TRANSFER: {best}', flush=True)

if __name__ == '__main__':
    main()
