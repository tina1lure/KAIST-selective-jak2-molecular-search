# Selective JAK2 Molecular Search

A course research project combining docking-score prediction, graph-based molecular search, and online docking feedback to find diverse molecules with favorable JAK2 selectivity over LCK.

**Author:** Eunyeong Jo · **Final submission:** Predictor v21 + Loop v29h_s222_gp12

This repository archives the code, training configuration, report, and experimental evidence from the final submitted solution. The final variant achieved **mean F = −1.96307** with **20 valid candidates** and **100 docking calls** in one official local-grader run.

[Read the final report](report.pdf) · [Training details](training/README.md) · [Loop comparison data](results/loop_comparison.csv)

![Prediction and search pipeline](assets/fig1_pipeline.png)

## Research question

How can a molecular optimization loop allocate a small docking budget to improve a diverse set of 20 candidates, rather than repeatedly evaluating similar high-scoring molecules?

The objective is minimized:

```text
F(m) = s_JAK2(m) − min(s_LCK(m), −8.1) + 10 × (1 − QED(m))
```

The course task limits the search to 100 docking calls shared by JAK2 and LCK and 30 minutes of active search time. Final candidates must be absent from DOCKSTRING by canonical SMILES and satisfy pairwise RDKit path6 Tanimoto similarity below 0.75. The search timer pauses during docking; active time is therefore different from total wall time.

## Method

- **Docking-score Predictor:** a 34-model molecular ensemble (MLP, D-MPNN, HybridV5/V6, and GINE-VN) predicts scores for 58 reference targets. Frozen ESM-2 embeddings and 3-mer features support residual dual-kernel transfer to new proteins.
- **Molecular generation:** a graph genetic algorithm applies mutation and crossover to development-time seed molecules.
- **Selective rescoring:** five MLPs screen candidates cheaply; eight D-MPNNs are added for selected candidates. The Loop uses this Base-13 ensemble, while the standalone Predictor also uses Mega-21.
- **Slot-gain selection:** candidates are ranked by expected improvement over the member they could replace, accounting for similarity conflicts.
- **Docking allocation:** JAK2 is docked first. A lower bound on F determines whether an LCK call could still improve the current set.
- **Online feedback:** separate residual Tanimoto GPs correct JAK2 and LCK predictions using observed docking scores.

## Measured results

### Loop comparison

| Variant | Selection policy | Mean F ↓ | Valid candidates | Docking calls |
| --- | --- | ---: | ---: | ---: |
| v23b | Predicted-score shortlist | −1.87888 | 20/20 | 100 |
| v27a | Expanded shortlist + slot gain | −1.90993 | 20/20 | 100 |
| **v29h (final)** | **Slot gain + LCK residual GP reg=0.12** | **−1.96307** | **20/20** | **100** |

These are one-run comparisons using the same seed offset (+222), initial weights, budget, and time limit. v27a jointly changes shortlist size and ranking, so their individual effects are not isolated. A different-seed run performed substantially worse; repeated-run uncertainty and statistical significance have not been established. The report includes failure cases and this seed sensitivity.

![Loop comparisons and failure cases](assets/fig3_loop_ablation.png)

### New-protein transfer module

The final dual-kernel module obtained **LOPO-58 RMSE 0.8381** and **Hard-18 RMSE 0.8986** on 260,155 molecules. This evaluation supplies observed scores for the other 57 targets to the transfer module. These values are **module-only evaluation metrics**, not end-to-end Predictor benchmark scores. Exact outputs are in [the evaluation log](results/prot21_dual_lopo.out).

![Protein transfer comparison](assets/fig2_predictor.png)

## Repository contents

```text
code/                    Final submitted Predictor and Loop implementation
training/                Submitted preprocessing and training sources/configuration
results/                 Submitted experiment JSONs and logs; derived comparison CSV
assets/                  Three figures from the final report
report.pdf               Public copy of the final report (Korean)
pyproject.toml            Submitted environment specification
uv.lock                  Submitted dependency lock
.python-version          Submitted Python version (3.12.10)
snapshot_manifest.json   SHA-256 hashes of the files copied from the final ZIP
```

The [snapshot manifest](snapshot_manifest.json) records the hashes of the unchanged submission files and the edits made for publication. The public copy removes the student ID from the report, redacts local paths in one log, and omits one unused development script.

## Environment and reproduction

The original environment targets Linux x86_64 with Python 3.12.10 and PyTorch 2.5.1+cu121. Restore the locked dependencies with:

```bash
uv sync --locked --no-install-project --no-default-groups
```

Training requires the original course datasets, sufficient GPU resources, and access to the pinned ESM-2 model downloads. Place the three source datasets in a sibling `data/` directory, as expected by the submitted scripts:

```text
workspace/
├── selective-jak2-molecular-search/
└── data/
    ├── dockstring.tsv
    ├── dockstring_targets.tsv
    └── chembl24_canon_train.smiles
```

Then, from the repository root:

```bash
PYTHONHASHSEED=42 uv run --locked --no-default-groups python training/train.py --config training/config.json
```

See [training/README.md](training/README.md) for the model schedules, seeds, missing-value treatment, and frozen seed-selection reconstruction.

**Availability:** trained weights, pretrained model copies, datasets, and the course grader are not included. Predictor inference requires the matching generated artifacts. The Loop additionally requires the course `ctx` interface and docking backend; this archive does not supply a standalone docking runner.

The preprocessing fixes and training schedules were checked against the available original scripts and logs. A complete 34-model retraining was not run as part of this archive preparation, and bitwise reproduction on different GPU hardware is not claimed.

## Provenance

This work was developed for the AI Chemistry final project. The implementation uses course-provided interfaces and utilities along with external libraries. Source citations and model details are in the report and training guide.

The public archive omits the final submission ZIP, course handouts, original datasets, official grader, credential files, and development-machine backups.

Related methods and resources include DOCKSTRING (García-Ortegón et al., 2022), ESM-2 (Lin et al., 2023), D-MPNN (Yang et al., 2019), and graph-based genetic algorithms (Jensen, 2019). The ESM-2 models are frozen representation models; no external supervised affinity labels were used.
