"""Extract frozen multi-scale ESM-2 (35M/150M/650M) + 3-mer protein features into esm2_v5_multi.npz."""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, EsmModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from predictor import seq_3mer_vec

CACHE_DIR = Path(os.environ.get("AICHEM_CACHE_DIR", str(ROOT / "cache")))
ART_DIR = ROOT / "artifacts"


@torch.inference_mode()
def encode_all(model_dir: Path, sequences: list[str], device: torch.device) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    mdl = EsmModel.from_pretrained(model_dir, local_files_only=True).float().to(device).eval()
    embs = []
    for s in sequences:
        clean = "".join(s.upper().split())
        enc = tok(clean, return_tensors="pt", truncation=True, max_length=2048).to(device)
        out = mdl(**enc, output_hidden_states=True)
        hs = torch.stack(out.hidden_states[-4:], dim=0)[:, 0, 1:-1, :].float()
        pooled = hs.mean(dim=0).mean(dim=0)
        # Match the original protein cache and Predictor._embed_esm: normalize
        # each protein before centering the training proteins in prep_prot_v21.
        pooled = pooled / pooled.norm().clamp(min=1e-8)
        embs.append(pooled.cpu().numpy().astype(np.float32))
    del mdl
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.stack(embs, axis=0)


def main():
    meta = np.load(CACHE_DIR / "meta.npz", allow_pickle=True)
    sequences = meta["sequences"].tolist()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    e35_4 = encode_all(ART_DIR / "esm2_35m", sequences, device)
    e150_4 = encode_all(ART_DIR / "esm2_150m", sequences, device)
    e650_4 = encode_all(ART_DIR / "esm2_650m", sequences, device)
    e3mer = np.stack([seq_3mer_vec(s) for s in sequences], axis=0).astype(np.float32)

    out_path = CACHE_DIR / "esm2_v5_multi.npz"
    np.savez(out_path, e35_4=e35_4, e150_4=e150_4, e650_4=e650_4, e3mer=e3mer)
    print(f"Saved {out_path} ({len(sequences)} proteins)", flush=True)


if __name__ == "__main__":
    main()
