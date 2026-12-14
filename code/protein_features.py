"""Protein sequence features (1/2/3-mer + physicochemical) and ESM-2 helpers."""
from __future__ import annotations
import numpy as np

AA_ORDER = 'ACDEFGHIKLMNPQRSTVWY'
AA_IDX = {a: i for i, a in enumerate(AA_ORDER)}
# Hydropathy (Kyte-Doolittle), charge, volume, aromaticity
_HYDRO = {'A':1.8,'C':2.5,'D':-3.5,'E':-3.5,'F':2.8,'G':-0.4,'H':-3.2,'I':4.5,'K':-3.9,'L':3.8,
          'M':1.9,'N':-3.5,'P':-1.6,'Q':-3.5,'R':-4.5,'S':-0.8,'T':-0.7,'V':4.2,'W':-0.9,'Y':-1.3}
_CHARGE = {'D':-1.0,'E':-1.0,'K':1.0,'R':1.0,'H':0.5}
_AROM = {'F':1.0,'W':1.0,'Y':1.0,'H':0.5}


def seq_kmer_features(seq: str) -> np.ndarray:
    s = ''.join(c for c in seq.upper() if c in AA_IDX)
    L = max(len(s), 1)
    f1 = np.zeros(20, dtype=np.float32)
    f2 = np.zeros(400, dtype=np.float32)
    f3 = np.zeros(512, dtype=np.float32)  # hashed 3-mers
    hydro, chg, arom = 0.0, 0.0, 0.0
    for i, c in enumerate(s):
        idx = AA_IDX[c]
        f1[idx] += 1.0
        hydro += _HYDRO.get(c, 0.0)
        chg += _CHARGE.get(c, 0.0)
        arom += _AROM.get(c, 0.0)
        if i + 1 < L:
            f2[idx * 20 + AA_IDX[s[i + 1]]] += 1.0
        if i + 2 < L:
            h = (idx * 400 + AA_IDX[s[i + 1]] * 20 + AA_IDX[s[i + 2]]) % 512
            f3[h] += 1.0
    f1 /= L
    f2 /= max(L - 1, 1)
    f3 /= max(L - 2, 1)
    phy = np.array([np.log1p(L) / 10.0, hydro / L, chg / L, arom / L], dtype=np.float32)
    # Normalize each block
    for arr in (f1, f2, f3):
        n = np.linalg.norm(arr)
        if n > 1e-8:
            arr /= n
    return np.concatenate([f1, f2, f3, phy])
