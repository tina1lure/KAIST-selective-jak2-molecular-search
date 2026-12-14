"""Build precomputed atom/bond graph cache (hybrid_graphs_v5.npz) for Mega-21 training."""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from mega_infer_v9 import _atom_f, _bond_f

CACHE_DIR = Path(os.environ.get("AICHEM_CACHE_DIR", str(ROOT / "cache")))


def main():
    # prepare_data.py writes molecule order separately from target metadata.
    smiles_list = (CACHE_DIR / "smiles.txt").read_text(encoding="utf-8").splitlines()
    atom_xs, edge_srcs, edge_dsts, rev_edges, edge_attrs = [], [], [], [], []
    atom_ptr = [0]
    edge_ptr = [0]

    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            atom_xs.append(np.zeros((1, 47), dtype=np.uint8))
            atom_ptr.append(atom_ptr[-1] + 1)
            edge_ptr.append(edge_ptr[-1])
            continue
        ax = np.array([_atom_f(a) for a in mol.GetAtoms()], dtype=np.float32)
        # Inference features already scale mass by 0.01; the training collator
        # applies that scaling itself. Store the original integer cache values.
        ax[:, -1] = np.rint(ax[:, -1] * 100.0)
        atom_xs.append(ax.astype(np.uint8))
        src, dst, ea = [], [], []
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            bf = _bond_f(b)
            src.extend([u, v])
            dst.extend([v, u])
            ea.extend([bf, bf])
        if src:
            edge_srcs.append(np.array(src, dtype=np.int32))
            edge_dsts.append(np.array(dst, dtype=np.int32))
            rev = np.arange(len(src), dtype=np.int32)
            rev[0::2] += 1
            rev[1::2] -= 1
            rev_edges.append(rev)
            edge_attrs.append(np.array(ea, dtype=np.uint8))
        atom_ptr.append(atom_ptr[-1] + len(ax))
        edge_ptr.append(edge_ptr[-1] + len(src))

    np.savez(
        CACHE_DIR / "hybrid_graphs_v5.npz",
        atom_x=np.concatenate(atom_xs, axis=0),
        edge_src=np.concatenate(edge_srcs, axis=0) if edge_srcs else np.zeros((0,), dtype=np.int32),
        edge_dst=np.concatenate(edge_dsts, axis=0) if edge_dsts else np.zeros((0,), dtype=np.int32),
        rev_edge=np.concatenate(rev_edges, axis=0) if rev_edges else np.zeros((0,), dtype=np.int32),
        edge_attr=np.concatenate(edge_attrs, axis=0) if edge_attrs else np.zeros((0, 12), dtype=np.uint8),
        atom_ptr=np.array(atom_ptr, dtype=np.int64),
        edge_ptr=np.array(edge_ptr, dtype=np.int64),
    )
    out_path = CACHE_DIR / "hybrid_graphs_v5.npz"
    print(f"[Done] Saved hybrid_graphs_v5.npz to {out_path}")


if __name__ == "__main__":
    main()
