"""Precompute compact uint8 fingerprints + float32 descriptors + 5-fold Murcko scaffold splits."""
from __future__ import annotations
import os
import csv
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / 'code'))
from mol_features import DESC_DIM, FP_DIM, compute_descriptors

DATA_DIR = PROJECT_DIR.parent / 'data'
CACHE_DIR = Path(os.environ.get('AICHEM_CACHE_DIR', str(Path(__file__).resolve().parents[1] / 'cache')))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

_M2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
_M3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048, includeChirality=False)
_AP = rdFingerprintGenerator.GetAtomPairGenerator(minDistance=1, maxDistance=30, includeChirality=False, use2D=True, fpSize=1024)
_TT = rdFingerprintGenerator.GetTopologicalTorsionGenerator(torsionAtomCount=4, includeChirality=False, fpSize=1024)


def _worker(chunk: list[str]):
    fps = np.empty((len(chunk), FP_DIM), dtype=np.uint8)
    descs = np.empty((len(chunk), DESC_DIM), dtype=np.float32)
    scaffolds = []
    for i, smi in enumerate(chunk):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            fps[i] = 0
            descs[i] = 0.0
            scaffolds.append('')
            continue
        m2 = np.clip(_M2.GetCountFingerprintAsNumPy(mol), 0, 255).astype(np.uint8)
        m3 = np.clip(_M3.GetCountFingerprintAsNumPy(mol), 0, 255).astype(np.uint8)
        ap = np.clip(_AP.GetCountFingerprintAsNumPy(mol), 0, 255).astype(np.uint8)
        tt = np.clip(_TT.GetCountFingerprintAsNumPy(mol), 0, 255).astype(np.uint8)
        maccs = np.array(list(MACCSkeys.GenMACCSKeys(mol)), dtype=np.uint8)
        fps[i] = np.concatenate([m2, m3, ap, tt, maccs])
        descs[i] = compute_descriptors(mol)
        try:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        except Exception:
            scaf = smi
        scaffolds.append(scaf)
    return fps, descs, scaffolds


def main():
    t0 = time.time()
    targets, sequences = [], []
    with open(DATA_DIR / 'dockstring_targets.tsv', 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f, delimiter='\t'):
            targets.append(row['target'])
            sequences.append(row['sequence'])

    smiles_list, y_rows = [], []
    with open(DATA_DIR / 'dockstring.tsv', 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f, delimiter='\t'):
            smiles_list.append(row['smiles'])
            y_rows.append([float(row[t]) if row.get(t, '') != '' else np.nan for t in targets])

    n = len(smiles_list)
    Y = np.array(y_rows, dtype=np.float32)
    print(f'Loaded {n} molecules, {len(targets)} targets in {time.time()-t0:.1f}s', flush=True)

    chunks = [smiles_list[i:i+4096] for i in range(0, n, 4096)]
    X_fp = np.empty((n, FP_DIM), dtype=np.uint8)
    X_desc = np.empty((n, DESC_DIM), dtype=np.float32)
    scaffolds = []
    offset = 0
    with ProcessPoolExecutor(max_workers=16) as ex:
        for idx, (fp_c, d_c, s_c) in enumerate(ex.map(_worker, chunks)):
            m = len(s_c)
            X_fp[offset:offset+m] = fp_c
            X_desc[offset:offset+m] = d_c
            scaffolds.extend(s_c)
            offset += m
            if (idx + 1) % 16 == 0 or offset == n:
                print(f'Featurized {offset}/{n} ({time.time()-t0:.1f}s)', flush=True)

    scaf_to_idx = defaultdict(list)
    for i, s in enumerate(scaffolds):
        scaf_to_idx[s].append(i)
    sorted_scafs = sorted(scaf_to_idx.values(), key=lambda g: (-len(g), g[0]))
    fold_sizes = [0] * 5
    folds = np.zeros(n, dtype=np.int8)
    for group in sorted_scafs:
        bf = int(np.argmin(fold_sizes))
        for idx in group:
            folds[idx] = bf
        fold_sizes[bf] += len(group)

    np.save(CACHE_DIR / 'X_fp.npy', X_fp)
    np.save(CACHE_DIR / 'X_desc.npy', X_desc)
    np.save(CACHE_DIR / 'Y_targets.npy', Y)
    np.save(CACHE_DIR / 'scaffold_folds.npy', folds)
    np.savez(CACHE_DIR / 'meta.npz', targets=np.array(targets), sequences=np.array(sequences))
    (CACHE_DIR / 'smiles.txt').write_text('\n'.join(smiles_list) + '\n', encoding='utf-8')
    print(f'DONE! Saved compact cache ({X_fp.nbytes/1e9:.2f}GB fp + {X_desc.nbytes/1e6:.1f}MB desc) in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
