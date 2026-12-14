"""Assemble predictor_config.json matching the exact submitted Base-13 ensemble weights."""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = Path(os.environ.get("AICHEM_CACHE_DIR", str(ROOT / "cache")))
ART_DIR = ROOT / "artifacts"

# Exact Base-13 ensemble weights (MLP sum = 0.30, D-MPNN sum = 0.70)
MLP_SPEC = [
    ("mlp_fold0.safetensors", 0.06),
    ("mlp_opt_fold1.safetensors", 0.06),
    ("mlp_opt_fold2.safetensors", 0.06),
    ("mlp_opt_fold3.safetensors", 0.06),
    ("mlp_opt_fold4.safetensors", 0.06),
]

GNN_SPEC = [
    ("dmpnn_wide_fold0.safetensors", 0.09),
    ("dmpnn_wide_fold1.safetensors", 0.09),
    ("dmpnn_wide_fold2.safetensors", 0.09),
    ("dmpnn_wide_fold3.safetensors", 0.09),
    ("dmpnn_wide_fold4.safetensors", 0.09),
    ("dmpnn_fold0.safetensors", 0.25 / 3.0),
    ("dmpnn_full_s101.safetensors", 0.25 / 3.0),
    ("dmpnn_full_s202.safetensors", 0.25 / 3.0),
]


def _build_entries(spec: list[tuple[str, float]]) -> list[dict]:
    entries = []
    for fname, w in spec:
        p = ART_DIR / fname
        if p.exists():
            entries.append({"weights": fname, "meta": p.with_suffix(".json").name, "weight": w})
    return entries


def main():
    meta = np.load(CACHE_DIR / "meta.npz", allow_pickle=True)
    targets = meta["targets"].tolist()
    sequences = meta["sequences"].tolist()

    ART_DIR.mkdir(parents=True, exist_ok=True)
    mlp_entries = _build_entries(MLP_SPEC)
    gnn_entries = _build_entries(GNN_SPEC)

    # Renormalize only if a partial subset of models is present
    total_w = sum(e["weight"] for e in mlp_entries) + sum(e["weight"] for e in gnn_entries)
    if total_w > 0 and abs(total_w - 1.0) > 1e-9:
        for e in mlp_entries:
            e["weight"] /= total_w
        for e in gnn_entries:
            e["weight"] /= total_w

    cfg = {
        "targets": targets,
        "sequences": sequences,
        "mlp_models": mlp_entries,
        "gnn_models": gnn_entries,
        "esm_dir": "esm2_35m",
    }
    (ART_DIR / "predictor_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    mlp_sum = sum(e["weight"] for e in mlp_entries)
    gnn_sum = sum(e["weight"] for e in gnn_entries)
    print(f"Assembled predictor_config.json: {len(mlp_entries)} MLPs (sum={mlp_sum:.2f}) + {len(gnn_entries)} D-MPNNs (sum={gnn_sum:.2f})", flush=True)


if __name__ == "__main__":
    main()
