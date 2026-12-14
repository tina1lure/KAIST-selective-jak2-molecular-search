"""Shared molecular featurization for Predictor training, inference, and Loop."""
from __future__ import annotations
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, QED, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')

_MORGAN2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
_MORGAN3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048, includeChirality=False)
_ATOMPAIR = rdFingerprintGenerator.GetAtomPairGenerator(minDistance=1, maxDistance=30, includeChirality=False, use2D=True, fpSize=1024)
_TORSION = rdFingerprintGenerator.GetTopologicalTorsionGenerator(torsionAtomCount=4, includeChirality=False, fpSize=1024)

FP_DIM = 2048 + 2048 + 1024 + 1024 + 167  # 6311
DESC_DIM = 74
TOTAL_DIM = FP_DIM + DESC_DIM  # 6385


def _safe_float(v: float) -> float:
    if v is None or not np.isfinite(v):
        return 0.0
    return float(np.clip(v, -1e6, 1e6))


def compute_descriptors(mol: Chem.Mol) -> np.ndarray:
    vals = [
        Descriptors.MolWt(mol),
        Descriptors.ExactMolWt(mol),
        float(mol.GetNumHeavyAtoms()),
        Descriptors.MolLogP(mol),
        Descriptors.MolMR(mol),
        Descriptors.TPSA(mol),
        Descriptors.LabuteASA(mol),
        float(Descriptors.NumHDonors(mol)),
        float(Descriptors.NumHAcceptors(mol)),
        float(Descriptors.NumHeteroatoms(mol)),
        float(Descriptors.NumRotatableBonds(mol)),
        float(Descriptors.RingCount(mol)),
        float(Descriptors.NumAromaticRings(mol)),
        float(Descriptors.NumAliphaticRings(mol)),
        float(Descriptors.NumSaturatedRings(mol)),
        float(Descriptors.NumAromaticHeterocycles(mol)),
        float(Descriptors.NumAliphaticHeterocycles(mol)),
        float(Descriptors.NumAromaticCarbocycles(mol)),
        float(Descriptors.NumAliphaticCarbocycles(mol)),
        Descriptors.FractionCSP3(mol),
        Descriptors.BertzCT(mol),
        Descriptors.BalabanJ(mol),
        Descriptors.HallKierAlpha(mol),
        Descriptors.Kappa1(mol),
        Descriptors.Kappa2(mol),
        Descriptors.Kappa3(mol),
        Descriptors.Chi0v(mol),
        Descriptors.Chi1v(mol),
        Descriptors.Chi2v(mol),
        Descriptors.Chi3v(mol),
        Descriptors.Chi4v(mol),
        Descriptors.Chi0n(mol),
        Descriptors.Chi1n(mol),
        Descriptors.Chi2n(mol),
        Descriptors.Chi3n(mol),
        Descriptors.Chi4n(mol),
        float(Descriptors.NHOHCount(mol)),
        float(Descriptors.NOCount(mol)),
        float(Descriptors.NumValenceElectrons(mol)),
        QED.qed(mol),
        float(rdMolDescriptors.CalcNumBridgeheadAtoms(mol)),
        float(rdMolDescriptors.CalcNumSpiroAtoms(mol)),
        float(rdMolDescriptors.CalcNumAmideBonds(mol)),
        float(Chem.GetFormalCharge(mol)),
        # VSA descriptors (30 dims: PEOE_VSA1..14, SMR_VSA1..10, SlogP_VSA1..6)
        Descriptors.PEOE_VSA1(mol), Descriptors.PEOE_VSA2(mol), Descriptors.PEOE_VSA3(mol),
        Descriptors.PEOE_VSA4(mol), Descriptors.PEOE_VSA5(mol), Descriptors.PEOE_VSA6(mol),
        Descriptors.PEOE_VSA7(mol), Descriptors.PEOE_VSA8(mol), Descriptors.PEOE_VSA9(mol),
        Descriptors.PEOE_VSA10(mol), Descriptors.PEOE_VSA11(mol), Descriptors.PEOE_VSA12(mol),
        Descriptors.PEOE_VSA13(mol), Descriptors.PEOE_VSA14(mol),
        Descriptors.SMR_VSA1(mol), Descriptors.SMR_VSA2(mol), Descriptors.SMR_VSA3(mol),
        Descriptors.SMR_VSA4(mol), Descriptors.SMR_VSA5(mol), Descriptors.SMR_VSA6(mol),
        Descriptors.SMR_VSA7(mol), Descriptors.SMR_VSA8(mol), Descriptors.SMR_VSA9(mol),
        Descriptors.SMR_VSA10(mol),
        Descriptors.SlogP_VSA1(mol), Descriptors.SlogP_VSA2(mol), Descriptors.SlogP_VSA3(mol),
        Descriptors.SlogP_VSA4(mol), Descriptors.SlogP_VSA5(mol), Descriptors.SlogP_VSA6(mol),
    ]
    return np.array([_safe_float(x) for x in vals], dtype=np.float32)


def featurize_smiles(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(TOTAL_DIM, dtype=np.float32)
    m2 = np.log1p(_MORGAN2.GetCountFingerprintAsNumPy(mol).astype(np.float32))
    m3 = np.log1p(_MORGAN3.GetCountFingerprintAsNumPy(mol).astype(np.float32))
    ap = np.log1p(_ATOMPAIR.GetCountFingerprintAsNumPy(mol).astype(np.float32))
    tt = np.log1p(_TORSION.GetCountFingerprintAsNumPy(mol).astype(np.float32))
    maccs = np.array(list(MACCSkeys.GenMACCSKeys(mol)), dtype=np.float32)
    desc = compute_descriptors(mol)
    return np.concatenate([m2, m3, ap, tt, maccs, desc])


def featurize_batch(smiles_list: list[str]) -> np.ndarray:
    if not smiles_list:
        return np.zeros((0, TOTAL_DIM), dtype=np.float32)
    return np.stack([featurize_smiles(s) for s in smiles_list], axis=0)
