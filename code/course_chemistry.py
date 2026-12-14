"""EDITABLE EXAMPLE: batched molecular similarity, with no candidate selection.

You may edit, replace or remove this file and use your own implementation.
These functions and their signatures are examples, not submission requirements.
The evaluator uses its own instructor-controlled eligibility implementation.

The initial example computes the official path6 Tanimoto similarity. Inputs
stay in the same order, including duplicates. Invalid SMILES raise ValueError
so you can decide how to handle them without silently losing alignment.
You decide which candidates survive a similarity conflict, using your scores,
uncertainty, diversity strategy or another method.

Requires RDKit and NumPy in your locked environment. The full-matrix function
uses O(N*M) output memory. Use iter_tanimoto_batches() for larger candidate
pools; it stores fingerprints once and yields only batch_size rows at a time.
"""


def _fingerprints(smiles, cache):
    from rdkit import Chem

    if isinstance(smiles, (str, bytes)):
        raise ValueError("Expected an iterable of SMILES, not a single string")
    result = []
    for index, value in enumerate(smiles):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Invalid SMILES at input index {index}")
        if value not in cache:
            mol = Chem.MolFromSmiles(value)
            if mol is None or not mol.GetNumAtoms() or len(Chem.GetMolFrags(mol)) != 1:
                raise ValueError(f"Invalid SMILES at input index {index}: {value!r}")
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(0)
            cache[value] = Chem.RDKFingerprint(mol, minPath=1, maxPath=6, fpSize=2048,
                nBitsPerHash=2, useHs=True, tgtDensity=0.0, minSize=128,
                branchedPaths=True, useBondOrder=True)
        result.append(cache[value])
    return result


def _prepare(smiles, reference_smiles):
    cache = {}
    queries = _fingerprints(smiles, cache)
    references = queries if reference_smiles is None else _fingerprints(reference_smiles, cache)
    return queries, references


def _validate_batch_size(batch_size):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")


def _batches(queries, references, batch_size):
    import numpy as np
    from rdkit import DataStructs

    for start in range(0, len(queries), batch_size):
        chunk = queries[start:start + batch_size]
        values = np.empty((len(chunk), len(references)), dtype=float)
        for i, fingerprint in enumerate(chunk):
            values[i] = DataStructs.BulkTanimotoSimilarity(fingerprint, references)
        yield start, values


def batch_tanimoto_similarity(smiles, reference_smiles=None, batch_size=256):
    """Return an N-by-M NumPy similarity matrix; omitted references reuse the input set.

    Values[i, j] compares input i with reference j. This computes values only;
    it does not remove, reorder or select molecules.
    """
    import numpy as np

    _validate_batch_size(batch_size)
    queries, references = _prepare(smiles, reference_smiles)
    values = np.empty((len(queries), len(references)), dtype=float)
    for start, chunk in _batches(queries, references, batch_size):
        values[start:start + len(chunk)] = chunk
    return values


def iter_tanimoto_batches(smiles, reference_smiles=None, batch_size=256):
    """Yield (first_query_index, similarity_rows) with at most batch_size rows."""
    _validate_batch_size(batch_size)
    queries, references = _prepare(smiles, reference_smiles)
    yield from _batches(queries, references, batch_size)


def path6_fingerprint(smiles):
    """Example single-molecule fingerprint helper for your own analysis."""
    return _fingerprints([smiles], {})[0]


def tanimoto_similarity(smiles_a, smiles_b):
    """Example single-pair convenience wrapper."""
    return float(batch_tanimoto_similarity([smiles_a], [smiles_b])[0, 0])
