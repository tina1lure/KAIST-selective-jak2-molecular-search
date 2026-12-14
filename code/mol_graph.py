"""Pure-PyTorch/RDKit molecular graph featurizer for Directed MPNN (D-MPNN)."""
from __future__ import annotations
import numpy as np
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

ATOM_LIST = [6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14]  # C,N,O,F,P,S,Cl,Br,I,B,Si + other
HYB_LIST = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

ATOM_FDIM = 40
BOND_FDIM = 9


def _onehot(val, choices):
    vec = [0.0] * (len(choices) + 1)
    try:
        vec[choices.index(val)] = 1.0
    except ValueError:
        vec[-1] = 1.0
    return vec


def atom_features(atom: Chem.Atom) -> list[float]:
    f = []
    f.extend(_onehot(atom.GetAtomicNum(), ATOM_LIST))          # 12
    f.extend(_onehot(atom.GetTotalDegree(), [0, 1, 2, 3, 4, 5])) # 7
    f.extend(_onehot(atom.GetFormalCharge(), [-1, 0, 1, 2]))   # 5
    f.extend(_onehot(atom.GetTotalNumHs(), [0, 1, 2, 3]))      # 5
    f.extend(_onehot(atom.GetHybridization(), HYB_LIST))       # 6
    f.append(1.0 if atom.GetIsAromatic() else 0.0)             # 1
    f.append(1.0 if atom.IsInRing() else 0.0)                  # 1
    f.append(1.0 if atom.IsInRingSize(5) else 0.0)             # 1
    f.append(1.0 if atom.IsInRingSize(6) else 0.0)             # 1
    f.append(atom.GetMass() * 0.01)                            # 1
    return f  # total 40


def bond_features(bond: Chem.Bond) -> list[float]:
    f = []
    f.extend(_onehot(bond.GetBondType(), BOND_TYPES))          # 5
    f.append(1.0 if bond.GetIsConjugated() else 0.0)           # 1
    f.append(1.0 if bond.IsInRing() else 0.0)                  # 1
    f.append(1.0 if bond.GetStereo() != Chem.rdchem.BondStereo.STEREONONE else 0.0) # 1
    f.append(1.0 if bond.GetBondType() == Chem.rdchem.BondType.AROMATIC else 0.0)   # 1
    return f  # total 9


def smiles_to_graph(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return (
            np.zeros((1, ATOM_FDIM), dtype=np.float32),
            np.zeros((0, BOND_FDIM), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )
    af = np.array([atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
    bf_list = []
    src_list = []
    dst_list = []
    rev_list = []
    for b in mol.GetBonds():
        u = b.GetBeginAtomIdx()
        v = b.GetEndAtomIdx()
        bf = bond_features(b)
        idx = len(src_list)
        src_list.append(u); dst_list.append(v); bf_list.append(bf); rev_list.append(idx + 1)
        src_list.append(v); dst_list.append(u); bf_list.append(bf); rev_list.append(idx)
    if not bf_list:
        bf_arr = np.zeros((0, BOND_FDIM), dtype=np.float32)
    else:
        bf_arr = np.array(bf_list, dtype=np.float32)
    return (
        af,
        bf_arr,
        np.array(src_list, dtype=np.int64),
        np.array(dst_list, dtype=np.int64),
        np.array(rev_list, dtype=np.int64),
    )


def collate_graphs(graphs: list):
    atom_feats = []
    bond_feats = []
    src_idx = []
    dst_idx = []
    rev_idx = []
    mol_idx = []
    atom_offset = 0
    edge_offset = 0
    for m_i, (af, bf, src, dst, rev) in enumerate(graphs):
        na = af.shape[0]
        ne = bf.shape[0]
        atom_feats.append(af)
        if ne > 0:
            bond_feats.append(bf)
            src_idx.append(src + atom_offset)
            dst_idx.append(dst + atom_offset)
            rev_idx.append(rev + edge_offset)
        mol_idx.append(np.full(na, m_i, dtype=np.int64))
        atom_offset += na
        edge_offset += ne
    af_t = torch.from_numpy(np.concatenate(atom_feats, axis=0))
    if bond_feats:
        bf_t = torch.from_numpy(np.concatenate(bond_feats, axis=0))
        src_t = torch.from_numpy(np.concatenate(src_idx, axis=0))
        dst_t = torch.from_numpy(np.concatenate(dst_idx, axis=0))
        rev_t = torch.from_numpy(np.concatenate(rev_idx, axis=0))
    else:
        bf_t = torch.zeros((0, BOND_FDIM), dtype=torch.float32)
        src_t = torch.zeros((0,), dtype=torch.int64)
        dst_t = torch.zeros((0,), dtype=torch.int64)
        rev_t = torch.zeros((0,), dtype=torch.int64)
    mol_t = torch.from_numpy(np.concatenate(mol_idx, axis=0))
    return af_t, bf_t, src_t, dst_t, rev_t, mol_t, len(graphs)
