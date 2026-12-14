import os, json
import numpy as np

from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
CACHE = os.environ.get("AICHEM_CACHE_DIR", str(ROOT / "cache"))
ART = str(ROOT / "artifacts")
OUT = str(ROOT / "artifacts" / "protein_transfer_v21.npz")

esm = np.load(os.path.join(CACHE, "esm2_v5_multi.npz"))
Y = np.load(os.path.join(CACHE, "Y_targets.npy")).astype(np.float64)
cfg = json.loads(open(os.path.join(ART, "predictor_config.json")).read())
T = len(cfg["sequences"])

# Compute col_mu, col_std, and top-16 SVD eigenvectors on full 58-target training matrix
global_mu = float(np.nanmean(Y))
cnt = np.sum(~np.isnan(Y), axis=1, keepdims=True)
row_mu = np.where(cnt > 0, np.nansum(Y, axis=1, keepdims=True) / np.maximum(cnt, 1), global_mu)
Y_f = Y.copy()
nm = np.isnan(Y_f)
if np.any(nm): Y_f[nm] = np.broadcast_to(row_mu, Y_f.shape)[nm]
R = Y_f - row_mu
col_mu = R.mean(axis=0)
R_dc = R - col_mu[None, :]
col_std = R_dc.std(axis=0).clip(min=1e-4)
G = R.T @ R
evals, evecs = np.linalg.eigh(G)
evecs16 = evecs[:, np.argsort(evals)[::-1][:16]]

keys = ["e35_4", "e150_4", "e650_4", "e3mer"]
ws = np.array([0.35, 0.25, 0.30, 0.10], dtype=np.float64)
gs_mix = np.array([3.0, 3.0, 3.0, 2.01], dtype=np.float64)
gs_rbf = np.array([2.2, 2.2, 2.2, 1.474], dtype=np.float64)

K_mix = np.zeros((T, T), dtype=np.float64)
K_rbf = np.zeros((T, T), dtype=np.float64)
save_dict = {
    "weights": ws.astype(np.float32),
    "gs_mix": gs_mix.astype(np.float32),
    "gs_rbf": gs_rbf.astype(np.float32),
    "col_mu": col_mu.astype(np.float32),
    "col_std": col_std.astype(np.float32),
    "evecs16": evecs16.astype(np.float32),
}
for k, w, gm, gr in zip(keys, ws, gs_mix, gs_rbf):
    E = esm[k].astype(np.float64)
    mu = E.mean(axis=0, keepdims=True)
    Ec = E - mu
    En = Ec / np.linalg.norm(Ec, axis=1, keepdims=True).clip(min=1e-8)
    d2 = np.maximum(np.sum((En[:, None, :] - En[None, :, :])**2, axis=-1), 0.0)
    K_mix += w * (0.5 * np.exp(-gm * d2) + 0.5 * np.exp(-gm * np.sqrt(d2 + 1e-12)))
    K_rbf += w * np.exp(-gr * d2)
    save_dict[f"{k}_mean"] = mu[0].astype(np.float32)
    save_dict[f"{k}_norm"] = En.astype(np.float32)

save_dict["inv_mix"] = np.linalg.inv(K_mix + 0.5 * np.eye(T)).astype(np.float32)
save_dict["inv_rbf"] = np.linalg.inv(K_rbf + 0.5 * np.eye(T)).astype(np.float32)
np.savez(OUT, **save_dict)
print("Saved protein_transfer_v21.npz cleanly!")
