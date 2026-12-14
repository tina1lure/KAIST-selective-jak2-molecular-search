"""OpenBabel-safe Graph Genetic Algorithm (Crossover + Ring Fusion + Bioisostere Mutations + BRICS)."""
from __future__ import annotations
import random
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, QED

RDLogger.DisableLog('rdApp.*')

ALLOWED_ATOMS = {6, 7, 8, 9, 15, 16, 17, 35}
BAD_SMARTS = [p for p in [
    Chem.MolFromSmarts('[O,S]-[O,S]'),
    Chem.MolFromSmarts('[#7]-[#8]'),
    Chem.MolFromSmarts('[#8]-[CX4]-[#8]'),
    Chem.MolFromSmarts('[#7]-[CX4]-[#8]'),
    Chem.MolFromSmarts('[#7]-[CX4]-[#7]'),
    Chem.MolFromSmarts('[N;+1][O;-1]'),
    Chem.MolFromSmarts('[N;X2]=[N;X2]'),
    Chem.MolFromSmarts('C=C=C'),
    Chem.MolFromSmarts('[#6]#[#6]'),
    Chem.MolFromSmarts('[F,Cl,Br,I][N,O,S]'),
    Chem.MolFromSmarts('[#7]-[#7]'),
] if p is not None]

APPEND_MOLS = [Chem.MolFromSmiles(s) for s in [
    'C', 'CC', 'C(C)C', 'F', 'Cl', 'O', 'OC', 'N', 'NC', 'N(C)C',
    'C#N', 'C(F)(F)F', 'C1CC1', 'C(=O)N', 'C(=O)NC', 'N1CCOCC1', 'N1CCCCC1', 'N1CCCC1',
]]


def canonical_clean(mol: Chem.Mol | None, min_heavy: int = 16, max_heavy: int = 38, min_qed: float = 0.72):
    if mol is None: return None
    try: Chem.SanitizeMol(mol)
    except Exception: return None
    if mol.GetNumAtoms() == 0: return None
    smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    if '.' in smi: return None
    mol2 = Chem.MolFromSmiles(smi)
    if mol2 is None: return None
    nh = mol2.GetNumHeavyAtoms()
    if nh < min_heavy or nh > max_heavy: return None
    for a in mol2.GetAtoms():
        if a.GetAtomicNum() not in ALLOWED_ATOMS or a.GetNumRadicalElectrons() > 0 or a.GetIsotope() != 0:
            return None
    ri = mol2.GetRingInfo()
    if ri.NumRings() > 6 or any(len(r) > 7 for r in ri.AtomRings()):
        return None
    if any(mol2.HasSubstructMatch(pat) for pat in BAD_SMARTS):
        return None
    try: q = float(QED.qed(mol2))
    except Exception: return None
    return (smi, q) if q >= min_qed else None


def _cut_nonring_bond(mol, rng):
    bonds = [b.GetIdx() for b in mol.GetBonds() if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE]
    if not bonds: return []
    try:
        frag = Chem.FragmentOnBonds(mol, [rng.choice(bonds)], addDummies=True, dummyLabels=[(1, 1)])
        return list(Chem.GetMolFrags(frag, asMols=True, sanitizeFrags=True))
    except Exception:
        return []


def _join_dummy_frags(f1, f2):
    try:
        rw = Chem.RWMol(Chem.CombineMols(f1, f2))
        dummies = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummies) != 2: return None
        d1, d2 = dummies
        n1, n2 = rw.GetAtomWithIdx(d1).GetNeighbors(), rw.GetAtomWithIdx(d2).GetNeighbors()
        if len(n1) != 1 or len(n2) != 1 or n1[0].GetIdx() == n2[0].GetIdx(): return None
        rw.AddBond(n1[0].GetIdx(), n2[0].GetIdx(), Chem.BondType.SINGLE)
        for d in sorted(dummies, reverse=True): rw.RemoveAtom(d)
        mol = rw.GetMol(); Chem.SanitizeMol(mol)
        return mol
    except Exception:
        return None


def crossover(smi_a, smi_b, rng):
    ma, mb = Chem.MolFromSmiles(smi_a), Chem.MolFromSmiles(smi_b)
    if ma is None or mb is None: return None
    fa, fb = _cut_nonring_bond(ma, rng), _cut_nonring_bond(mb, rng)
    if len(fa) == 2 and len(fb) == 2:
        c = _join_dummy_frags(rng.choice(fa), rng.choice(fb))
        if c is not None: return c
    return None


def mutate_mol(smi, rng, brics_frags=None):
    mol = Chem.MolFromSmiles(smi)
    if mol is None: return None
    op = rng.choices(
        ['append_atom', 'append_group', 'replace_atom', 'delete_leaf', 'ring_hetero', 'ring_fuse', 'ring_close', 'ring_open', 'bond_order', 'brics_swap'],
        weights=[20, 16, 18, 14, 15, 12, 6, 4, 4, 12 if brics_frags else 0], k=1)[0]
    rw = Chem.RWMol(mol); atoms = list(rw.GetAtoms())
    try:
        if op == 'append_atom':
            cands = [a.GetIdx() for a in atoms if a.GetAtomicNum() in (6, 7) and a.GetTotalNumHs() > 0 and a.GetFormalCharge() == 0]
            if not cands: return None
            ni = rw.AddAtom(Chem.Atom(rng.choices([6, 9, 17, 7, 8], weights=[38, 26, 14, 11, 11], k=1)[0]))
            rw.AddBond(rng.choice(cands), ni, Chem.BondType.SINGLE)
            return rw.GetMol()
        if op == 'append_group':
            cands = [a.GetIdx() for a in atoms if a.GetAtomicNum() == 6 and a.GetTotalNumHs() > 0 and a.GetFormalCharge() == 0]
            grp = rng.choice(APPEND_MOLS)
            if not cands or grp is None: return None
            rw2 = Chem.RWMol(Chem.CombineMols(mol, grp))
            rw2.AddBond(rng.choice(cands), mol.GetNumAtoms(), Chem.BondType.SINGLE)
            return rw2.GetMol()
        if op == 'replace_atom':
            cands = [a.GetIdx() for a in atoms if a.GetDegree() == 1 and not a.IsInRing() and a.GetBonds()[0].GetBondType() == Chem.BondType.SINGLE]
            if not cands: return None
            idx = rng.choice(cands); cur = rw.GetAtomWithIdx(idx).GetAtomicNum()
            rw.GetAtomWithIdx(idx).SetAtomicNum(rng.choice([e for e in (6, 7, 8, 9, 17) if e != cur]))
            return rw.GetMol()
        if op == 'delete_leaf':
            cands = [a.GetIdx() for a in atoms if a.GetDegree() == 1 and not a.IsInRing()]
            if not cands: return None
            rw.RemoveAtom(rng.choice(cands))
            return rw.GetMol()
        if op == 'ring_hetero':
            cands = [a.GetIdx() for a in atoms if a.IsInRing() and a.GetFormalCharge() == 0]
            if not cands: return None
            a = rw.GetAtomWithIdx(rng.choice(cands))
            nb_nums = {nb.GetAtomicNum() for nb in a.GetNeighbors()}
            if a.GetIsAromatic():
                if a.GetAtomicNum() == 6 and a.GetTotalNumHs() >= 1 and a.GetDegree() == 2 and 8 not in nb_nums:
                    a.SetAtomicNum(7); a.SetNumExplicitHs(0); return rw.GetMol()
                if a.GetAtomicNum() == 7 and a.GetDegree() == 2 and a.GetTotalNumHs() == 0:
                    a.SetAtomicNum(6); return rw.GetMol()
            else:
                if a.GetAtomicNum() == 6 and a.GetDegree() == 2 and a.GetTotalNumHs() == 2 and nb_nums == {6}:
                    a.SetAtomicNum(rng.choice([7, 8])); return rw.GetMol()
                if a.GetAtomicNum() in (7, 8) and a.GetDegree() == 2:
                    a.SetAtomicNum(6); return rw.GetMol()
            return None
        if op == 'ring_fuse':
            if mol.GetNumHeavyAtoms() > 30: return None
            ab = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()
                  if b.GetIsAromatic() and b.GetBeginAtom().GetAtomicNum() == 6 and b.GetEndAtom().GetAtomicNum() == 6
                  and b.GetBeginAtom().GetTotalNumHs() >= 1 and b.GetEndAtom().GetTotalNumHs() >= 1]
            if not ab: return None
            u, v = rng.choice(ab)
            elems = [6, 7, 6, 6] if rng.random() < 0.35 else [6, 6, 6, 6]
            nids = []
            for e in elems:
                at = Chem.Atom(e); at.SetIsAromatic(True); nids.append(rw.AddAtom(at))
            for x, y in [(u, nids[0]), (nids[0], nids[1]), (nids[1], nids[2]), (nids[2], nids[3]), (nids[3], v)]:
                rw.AddBond(x, y, Chem.BondType.AROMATIC)
            return rw.GetMol()
        if op == 'ring_close':
            dmat = Chem.GetDistanceMatrix(mol); na = mol.GetNumAtoms()
            pairs = [(i, j) for i in range(na) if mol.GetAtomWithIdx(i).GetAtomicNum() in (6, 7) and mol.GetAtomWithIdx(i).GetTotalNumHs() > 0
                     for j in range(i + 1, na) if dmat[i, j] in (4.0, 5.0) and mol.GetAtomWithIdx(j).GetAtomicNum() in (6, 7) and mol.GetAtomWithIdx(j).GetTotalNumHs() > 0]
            if not pairs: return None
            rw.AddBond(*rng.choice(pairs), Chem.BondType.SINGLE); return rw.GetMol()
        if op == 'ring_open':
            bonds = [b for b in mol.GetBonds() if b.IsInRing() and not b.GetIsAromatic() and b.GetBondType() == Chem.BondType.SINGLE]
            if not bonds: return None
            b = rng.choice(bonds); rw.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx()); return rw.GetMol()
        if op == 'bond_order':
            bonds = [b for b in mol.GetBonds() if not b.GetIsAromatic()]
            if not bonds: return None
            b = rng.choice(bonds); u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if b.GetBondType() == Chem.BondType.SINGLE and rw.GetAtomWithIdx(u).GetTotalNumHs() > 0 and rw.GetAtomWithIdx(v).GetTotalNumHs() > 0:
                rw.GetBondBetweenAtoms(u, v).SetBondType(Chem.BondType.DOUBLE); return rw.GetMol()
            if b.GetBondType() == Chem.BondType.DOUBLE:
                rw.GetBondBetweenAtoms(u, v).SetBondType(Chem.BondType.SINGLE); return rw.GetMol()
            return None
        if op == 'brics_swap' and brics_frags:
            fa = _cut_nonring_bond(mol, rng)
            if not fa: return None
            fm = Chem.MolFromSmiles(rng.choice(brics_frags))
            return _join_dummy_frags(max(fa, key=lambda m: m.GetNumHeavyAtoms()), fm) if fm else None
    except Exception:
        return None
    return None


def generate_offspring(parents, n_offspring, rng, brics_frags=None, seen=None, min_qed=0.74):
    if not parents: return []
    out, local_seen, attempts = [], set(seen) if seen else set(), 0
    while len(out) < n_offspring and attempts < n_offspring * 12:
        attempts += 1
        if len(parents) >= 2 and rng.random() < 0.35:
            child = crossover(*rng.sample(parents, 2), rng)
        else:
            child = mutate_mol(rng.choice(parents), rng, brics_frags)
            if child is not None and rng.random() < 0.30:
                try:
                    Chem.SanitizeMol(child)
                    m2 = mutate_mol(Chem.MolToSmiles(child), rng, brics_frags)
                    if m2 is not None: child = m2
                except Exception: pass
        res = canonical_clean(child, min_qed=min_qed)
        if res is None or res[0] in local_seen: continue
        local_seen.add(res[0]); out.append(res)
    return out
