"""Download and save frozen ESM-2 (35M/150M/650M) models at pinned commits into artifacts/."""
import os
from pathlib import Path
from transformers import AutoTokenizer, EsmModel

ROOT = Path(__file__).resolve().parents[1]
ART_DIR = ROOT / "artifacts"

MODELS = [
    ("facebook/esm2_t12_35M_UR50D", "6fbf070e65b0b7291e7bbcd451118c216cff79d8", "esm2_35m"),
    ("facebook/esm2_t30_150M_UR50D", "a695f6045e2e32885fa60af20c13cb35398ce30c", "esm2_150m"),
    ("facebook/esm2_t33_650M_UR50D", "08e4846e537177426273712802403f7ba8261b6c", "esm2_650m"),
]

def main():
    for repo, rev, dirname in MODELS:
        out = ART_DIR / dirname
        out.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {repo} @ {rev} -> {out}", flush=True)
        tok = AutoTokenizer.from_pretrained(repo, revision=rev)
        mdl = EsmModel.from_pretrained(repo, revision=rev)
        tok.save_pretrained(out)
        mdl.save_pretrained(out)
    print("All 3 ESM-2 models saved cleanly to artifacts/.", flush=True)

if __name__ == "__main__":
    main()
