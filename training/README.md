# Training Reproduction Guide (v21 Predictor & v29h Loop Seeds)

## 1. Data Split & Preprocessing
- **Ligand Split**: 5-Fold Murcko Scaffold Split (`val_fold` in `{0,1,2,3,4}`, `-1` for full-data training).
- **Missing Values**: Molecular models mask missing targets in the loss (`~isnan`); protein transfer imputes missing targets with each molecule's observed row-mean and predicts row-centered residuals.
- **Protein Features**: Frozen pretrained ESM-2 embeddings (`35M`, `150M`, `650M`, last four layers averaged, then residue mean pooling and per-protein L2 normalization, `local_files_only=True`) + L2-normalized 3-mer sequence composition (`e3mer`). Training-protein centering occurs after per-protein normalization.
- **Graph cache**: Molecule order comes from `cache/smiles.txt`, written by `prepare_data.py`. Atom/bond features are stored as `uint8`; the last atom feature is integer half-mass. The training collator scales this feature by `0.01` exactly once.

## 2. Pretrained Models (All Layers Frozen, 0 Fine-Tuned)
- `facebook/esm2_t12_35M_UR50D` (commit `6fbf070e65b0b7291e7bbcd451118c216cff79d8`, 12L, hidden=480)
- `facebook/esm2_t30_150M_UR50D` (commit `a695f6045e2e32885fa60af20c13cb35398ce30c`, 30L, hidden=640)
- `facebook/esm2_t33_650M_UR50D` (commit `08e4846e537177426273712802403f7ba8261b6c`, 33L, hidden=1280)
- `transformers==4.57.6`

## 3. Exact Seeds, Schedules & Ensemble Composition (34 Models)
- **Base-13 (weight 0.08; internal weights: MLP sum `0.30` [each `0.06`], D-MPNN sum `0.70` [wide `0.09` x5, fold0/full `0.25/3` x3])**:
  - `MLP` (5 models, `train_mlp.py`, `h=1280, blocks=4, dropout=0.15, bs=512, lr=1.5e-3, wd=1e-4`): fold 0 (`seed=42, epochs=35`); opt folds 1–4 (`seeds=201–204, epochs=16`)
  - `DMPNN` (8 models, `train_dmpnn.py`, `dropout=0.10, bs=256, lr=1.2e-3, wd=1e-4, epochs=25`): base fold 0 (`seed=42, h=512, d=5`), wide folds 0–4 (`seeds=300–304, h=640, d=6`), full-data `s101` (`h=512, d=5`), full-data `s202` (`h=640, d=6`)
- **Mega-21 (weight 0.92)**:
  - `HybridV5` (9 models): 5-fold `train_hybrid_v5.py` (`seed=500+fold, epochs=24, lr=1.1e-3, wd=1.2e-4`); full-data `train_hybrid_v5_full.py` `s701, s702` (`epochs=14, lr=1.05e-3, wd=1.3e-4`) and `s703, s704` (`epochs=15, lr=1.0e-3, wd=1.3e-4`)
  - `HybridV6` (5 models): 5-fold `train_hybrid_v6.py` (`seed=600+17*fold, epochs=18, lr=9.5e-4, wd=3.5e-4, dropout=0.22`)
  - `GINE-VN` (7 models): 5-fold `train_gine_vn_v8.py` (`seed=800+13*fold, epochs=16, lr=1.05e-3, wd=1.5e-4, dropout=0.16`); full-data `s800` (`epochs=13`) and `s801` (`epochs=16`)
- **Protein Transfer**: `scripts_v21/prep_prot_v21.py` -> `artifacts/protein_transfer_v21.npz` (Z-Score Mix KRR `reg=0.5` + SVD-16 RBF KRR `reg=0.5`); leak-free LOPO verification via `scripts_v21/eval_prot_v21_lopo.py`.

## 4. Full Reproduction Command
```bash
PYTHONHASHSEED=42 python training/train.py --config training/config.json
```

Place the provided datasets in `../data/` relative to the project root. The
entry point invokes `training/run_train_v21.sh`. `AICHEM_CACHE_DIR` can override
the default project-local `cache/` directory.

## 5. Frozen Loop Seed Selection

The final Loop starts from a library selected during development, before the
final v21 ensemble. Its ordered ChEMBL list consists of the original 1,285 seeds,
120 appended by the v5b high-QED/selectivity-similarity enrichment, and 160
additional molecules from the v6 HybridV5 screening list. The 332 DOCKSTRING
parents and 275 BRICS fragments are unchanged from the initial library.

`seed_selection_v29h.json` records the selected source row indices, their order,
dataset checksums, stage boundaries, and expected output checksum. Indices are
zero-based; DOCKSTRING indices exclude the header. This is a fixed selection
record, not a new screening experiment with v21 and not a record of Loop docking
observations. The manifest contains no docking labels or copies of the datasets.

`mine_seeds.py` reconstructs those selected molecules from the provided datasets,
canonicalizes the SMILES, regenerates BRICS fragments from the first 250 parents,
and verifies the complete output SHA-256 before writing it. It does not read the
existing `artifacts/loop_seeds.json`. To validate without overwriting artifacts:

```bash
python training/mine_seeds.py --data-dir ../data --output /tmp/rebuilt_loop_seeds.json
```

Re-running the historical initial miner alone would omit both enrichment stages;
re-ranking with the final ensemble would change the starting pool. The fixed
selection manifest is therefore used by the reproduction entry point.
