"""Leak-free Leave-One-Protein-Out (LOPO-58 & Hard-18) evaluation of the v21 Dual KRR protein transfer module.

Uses observed docking scores of the 57 training targets as inputs (excluding the held-out target from
embedding centering, row-mean, column mean/std normalization, and SVD-16 computation) and matches
the exact Z-score restoration (cmu_hat, cstd_hat) and SVD-16 projection in code/predictor.py.
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(os.environ.get("AICHEM_CACHE_DIR", str(ROOT / "cache")))
OUT_PATH = ROOT / "results" / "prot21_dual_lopo.out"


def main():
    esm = np.load(CACHE_DIR / "esm2_v5_multi.npz")
    Y = np.load(CACHE_DIR / "Y_targets.npy").astype(np.float64)
    N, T = Y.shape

    E3 = esm["e3mer"].astype(np.float64)
    E3n = E3 / np.linalg.norm(E3, axis=1, keepdims=True).clip(min=1e-8)
    S = E3n @ E3n.T
    np.fill_diagonal(S, -1.0)
    hard18 = np.argsort(S.max(axis=1))[:18]

    keys = ["e35_4", "e150_4", "e650_4", "e3mer"]
    ws = np.array([0.35, 0.25, 0.30, 0.10], dtype=np.float64)
    gs_mix = np.array([3.0, 3.0, 3.0, 2.01], dtype=np.float64)
    gs_rbf = np.array([2.2, 2.2, 2.2, 1.474], dtype=np.float64)
    embs = {k: esm[k].astype(np.float64) for k in keys}

    obs = ~np.isnan(Y)
    Y0 = np.where(obs, Y, 0.0)
    sum_all = Y0.sum(axis=1)
    cnt_all = obs.sum(axis=1)
    global_mu = float(Y[obs].mean())

    rmse_z, rmse_s, rmse_d = [], [], []
    for t in range(T):
        tr = [i for i in range(T) if i != t]

        # Build kernels strictly using training-target means (leak-free)
        K_mix_tr = np.zeros((T - 1, T - 1), dtype=np.float64)
        K_rbf_tr = np.zeros((T - 1, T - 1), dtype=np.float64)
        k_mix_t = np.zeros(T - 1, dtype=np.float64)
        k_rbf_t = np.zeros(T - 1, dtype=np.float64)
        for k, w, gm, gr in zip(keys, ws, gs_mix, gs_rbf):
            E = embs[k]
            mu_e = E[tr].mean(axis=0, keepdims=True)
            Ec_tr = E[tr] - mu_e
            En_tr = Ec_tr / np.linalg.norm(Ec_tr, axis=1, keepdims=True).clip(min=1e-8)
            d2_tr = np.maximum(2.0 - 2.0 * (En_tr @ En_tr.T), 0.0)
            K_mix_tr += w * (0.5 * np.exp(-gm * d2_tr) + 0.5 * np.exp(-gm * np.sqrt(d2_tr + 1e-12)))
            K_rbf_tr += w * np.exp(-gr * d2_tr)

            c_t = E[t] - mu_e[0]
            c_t = c_t / max(float(np.linalg.norm(c_t)), 1e-8)
            d2_t = np.maximum(2.0 - 2.0 * (c_t @ En_tr.T), 0.0)
            k_mix_t += w * (0.5 * np.exp(-gm * d2_t) + 0.5 * np.exp(-gm * np.sqrt(d2_t + 1e-12)))
            k_rbf_t += w * np.exp(-gr * d2_t)

        sum_tr = sum_all - Y0[:, t]
        cnt_tr = cnt_all - obs[:, t].astype(np.int64)
        row_mu = np.where(cnt_tr > 0, sum_tr / np.maximum(cnt_tr, 1), global_mu)

        Yt = Y[:, tr]
        ot = obs[:, tr]
        Rt = np.where(ot, Yt - row_mu[:, None], 0.0)
        col_mu = Rt.mean(axis=0)
        R_dc = Rt - col_mu[None, :]
        col_std = R_dc.std(axis=0).clip(min=1e-4)

        # Exact code/predictor.py lines 144-151 & 237-242 restoration
        inv_m = np.linalg.inv(K_mix_tr + 0.5 * np.eye(T - 1))
        alpha_z = k_mix_t @ inv_m
        cmu_hat = float(np.dot(alpha_z, col_mu))
        cstd_mean = float(np.mean(col_std))
        cstd_hat = cstd_mean + float(np.dot(alpha_z, col_std - cstd_mean))
        rz = cmu_hat + cstd_hat * ((R_dc / col_std[None, :]) @ alpha_z)

        G = Rt.T @ Rt
        evals, evecs = np.linalg.eigh(G)
        e16 = evecs[:, np.argsort(evals)[::-1][:16]]
        inv_r = np.linalg.inv(K_rbf_tr + 0.5 * np.eye(T - 1))
        alpha_r = k_rbf_t @ inv_r
        rs = Rt @ (e16 @ (e16.T @ alpha_r))

        rd = 0.5 * rz + 0.5 * rs
        m = obs[:, t]
        yt = Y[m, t]
        mu_m = row_mu[m]
        rmse_z.append(float(np.sqrt(np.mean((mu_m + rz[m] - yt) ** 2))))
        rmse_s.append(float(np.sqrt(np.mean((mu_m + rs[m] - yt) ** 2))))
        rmse_d.append(float(np.sqrt(np.mean((mu_m + rd[m] - yt) ** 2))))

    rmse_z, rmse_s, rmse_d = np.array(rmse_z), np.array(rmse_s), np.array(rmse_d)
    lines = [
        f"Exact Leak-Free Full-260K LOPO Verification matching code/predictor.py (N={N}, T={T}, reg=0.5)",
        f"Z-score Mix KRR (g=3.0)       | LOPO-58={rmse_z.mean():.5f} | Hard-18={rmse_z[hard18].mean():.5f}",
        f"SVD-16 RBF KRR (g=2.2)        | LOPO-58={rmse_s.mean():.5f} | Hard-18={rmse_s[hard18].mean():.5f}",
        f"Dual 50:50 Blend (v21 final)  | LOPO-58={rmse_d.mean():.5f} | Hard-18={rmse_d[hard18].mean():.5f}",
    ]
    out_txt = "\n".join(lines) + "\n"
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(out_txt, encoding="utf-8")
    print(out_txt, flush=True)


if __name__ == "__main__":
    main()
