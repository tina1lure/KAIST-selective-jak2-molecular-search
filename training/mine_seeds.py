"""Rebuild the frozen v29h seed library from provided dataset rows.

The seed library was selected during earlier development (1,285 + 120 + 160
ChEMBL molecules), not mined anew with the final v21 ensemble. The ordered
selection manifest preserves that decision. This script reads original dataset
rows, canonicalizes their SMILES and regenerates BRICS fragments; it never reads
the submitted loop_seeds.json or copies a saved output into place.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import BRICS

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("seed_selection_v29h.json")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonicalize(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid selected dataset SMILES: {smiles}")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def rebuild(data_dir: Path, manifest: dict) -> dict:
    for filename, expected in manifest["dataset_sha256"].items():
        actual = sha256(data_dir / filename)
        if actual != expected:
            raise ValueError(f"Dataset checksum differs for {filename}: {actual}")

    chembl_indices = manifest["chembl_rows"]
    wanted = set(chembl_indices)
    selected = {}
    with (data_dir / "chembl24_canon_train.smiles").open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            if index in wanted:
                selected[index] = canonicalize(line.strip())
    chembl = [selected[index] for index in chembl_indices]

    parent_indices = manifest["dockstring_rows"]
    wanted = set(parent_indices)
    selected = {}
    with (data_dir / "dockstring.tsv").open(encoding="utf-8") as stream:
        for index, row in enumerate(csv.DictReader(stream, delimiter="\t")):
            if index in wanted:
                selected[index] = canonicalize(row["smiles"])
    parents = [selected[index] for index in parent_indices]

    # Original mining rule: single-attachment fragments from the first 250
    # selected DOCKSTRING parents, sorted lexically and capped at 300.
    fragments = set()
    for smiles in parents[:250]:
        mol = Chem.MolFromSmiles(smiles)
        for fragment in BRICS.BRICSDecompose(mol, minFragmentSize=3):
            part = Chem.MolFromSmiles(fragment)
            if part is not None and 4 <= part.GetNumHeavyAtoms() <= 16 and fragment.count("*") == 1:
                fragments.add(fragment)
    result = {
        "chembl_seeds": chembl,
        "dockstring_parents": parents,
        "brics_frags": sorted(fragments)[:300],
    }
    counts = {key: len(values) for key, values in result.items()}
    if counts != manifest["expected_counts"]:
        raise ValueError(f"Rebuilt seed counts differ: {counts}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "loop_seeds.json")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    result = rebuild(args.data_dir, manifest)
    content = json.dumps(result, indent=2).encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    # Fail before touching an output if dataset/RDKit behavior changes the pool.
    if digest != manifest["expected_output_sha256"]:
        raise ValueError(f"Rebuilt seed content differs from v29h: {digest}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(content)
    print(json.dumps({"status": "reproduced", "output": str(args.output),
                      "sha256": digest, "counts": manifest["expected_counts"]}))


if __name__ == "__main__":
    main()
