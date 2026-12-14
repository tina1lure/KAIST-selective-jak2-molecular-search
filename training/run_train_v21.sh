#!/usr/bin/env bash
set -euo pipefail

# Final v21 Predictor + Loop Seed Reproduction Pipeline
# Execute from project root with: bash training/run_train_v21.sh
export AICHEM_CACHE_DIR="${AICHEM_CACHE_DIR:-$(pwd)/cache}"
mkdir -p "$AICHEM_CACHE_DIR" artifacts

# 1. Data preprocessing, pinned ESM-2 download, and graph/protein feature caches
python training/prepare_data.py
python training/download_esm.py
python training/scripts_v21/build_hybrid_graphs.py
python training/scripts_v21/build_esm2_multi.py

# 2. Base-13 Models (MLP x5, D-MPNN x8) -> saved directly to artifacts/
python training/train_mlp.py --val-fold 0 --seed 42 --hidden 1280 --blocks 4 --dropout 0.15 --wd 1e-4 --lr 1.5e-3 --epochs 35 --out artifacts/mlp_fold0.safetensors
for f in 1 2 3 4; do
  python training/train_mlp.py --val-fold "$f" --seed $((200 + f)) --hidden 1280 --blocks 4 --dropout 0.15 --wd 1e-4 --lr 1.5e-3 --epochs 16 --out "artifacts/mlp_opt_fold${f}.safetensors"
done

python training/train_dmpnn.py --val-fold 0 --seed 42 --hidden 512 --depth 5 --epochs 25 --out artifacts/dmpnn_fold0.safetensors
for f in 0 1 2 3 4; do
  python training/train_dmpnn.py --val-fold "$f" --seed $((300 + f)) --hidden 640 --depth 6 --epochs 25 --out "artifacts/dmpnn_wide_fold${f}.safetensors"
done
python training/train_dmpnn.py --val-fold -1 --seed 101 --hidden 512 --depth 5 --epochs 25 --out artifacts/dmpnn_full_s101.safetensors
python training/train_dmpnn.py --val-fold -1 --seed 202 --hidden 640 --depth 6 --epochs 25 --out artifacts/dmpnn_full_s202.safetensors

# 3. Mega-21 GNNs (HybridV5 x9, HybridV6 x5, GINE-VN x7) -> saved directly to artifacts/
for f in 0 1 2 3 4; do
  python training/scripts_v21/train_hybrid_v5.py --fold "$f" --epochs 24 --seed 500
  python training/scripts_v21/train_hybrid_v6.py --fold "$f" --epochs 18 --seed 600
  python training/scripts_v21/train_gine_vn_v8.py --fold "$f" --epochs 16 --seed 800
done
for s in 701 702; do
  python training/scripts_v21/train_hybrid_v5_full.py --seed "$s" --epochs 14 --lr 1.05e-3
done
for s in 703 704; do
  python training/scripts_v21/train_hybrid_v5_full.py --seed "$s" --epochs 15 --lr 1.0e-3
done
python training/scripts_v21/train_gine_vn_v8.py --fold -1 --epochs 13 --seed 800
python training/scripts_v21/train_gine_vn_v8.py --fold -1 --epochs 16 --seed 801

# 4. Assemble predictor_config.json & build Dual Multi-scale Protein Transfer (protein_transfer_v21.npz)
python training/assemble_artifacts.py
python training/scripts_v21/prep_prot_v21.py

# 5. Rebuild the fixed development-time seed selection from provided dataset rows.
# This preserves v29h's initial pool instead of re-ranking it with final weights.
python training/mine_seeds.py
