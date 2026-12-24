# Methodology

What the pipeline does and the design choices behind it. For the honest per-module
status (working / prototype / non-functional) see the table in the [README](../README.md#-status--known-limitations).

## Target and labels

- Target: *Mycobacterium tuberculosis* enoyl-ACP reductase **InhA** (bioactivity records from ChEMBL,
  fetched with `scripts/download_data.py`; the data itself is not committed).
- Regression label: pIC50. Classification label: active if pIC50 >= `--threshold` (default 6.0, i.e. IC50 <= 1 µM).

## QSAR baseline (`scripts/train_qsar.py`, `src/models/qsar_model.py`)

1. **Standardisation** — salts and tautomers normalised before featurisation (`src/data/mol_standardizer.py`).
2. **Features** — RDKit 2D descriptors (Lipinski, topological, extended; `src/data/descriptor_calculator.py`).
3. **Split** — Bemis–Murcko **scaffold split** by default (`src/data/scaffold_split.py`), so test compounds
   are structurally different from training compounds; random split is available for comparison.
4. **Preprocessing** — imputer and robust scaler are fitted on the training set only (no leakage).
5. **Model** — Random Forest; optional Optuna tuning (`--n-trials`) and MLflow tracking.
6. **Validation** — k-fold cross-validation (`src/evaluation/cross_validation.py`), probability calibration
   (`src/models/calibration.py`), applicability domain (`src/models/applicability_domain.py`) and split conformal
   prediction (`src/evaluation/conformal_prediction.py`).
7. **Provenance** — the saved metrics file records the git hash and dataset hash of the run.

## Beyond the baseline

| Stage | Code | Idea |
|---|---|---|
| Graph neural networks | `src/gnn/`, `scripts/train_gnn.py` | GCN / GAT / MPNN / AttentiveFP on molecular graphs |
| Generative design | `src/generation/`, `scripts/train_vae.py` | SMILES VAE with KL annealing, conditional VAE, DDPM/DDIM prototype |
| Optimisation | `src/generation/bayesian_optimizer.py` | From-scratch Gaussian-process Bayesian optimisation (UCB/EI/PI) |
| Docking | `src/docking/`, `scripts/run_docking.py` | AutoDock Vina wrapper (Vina and Open Babel installed separately) |
| Active learning | `src/active_learning/` | Uncertainty, query-by-committee and diversity sampling |
| ADMET | `src/admet/` | Rule-based endpoints (Lipinski/Veber, ESOL solubility, BBB and hERG rules); the fingerprint models need real assay data via `fit_endpoint()` and report `None` until then |
| SAR, knowledge graph | `src/analysis/`, `src/knowledge_graph/` | Exploratory modules |

## Limits of the evidence

No dataset is committed, so end-to-end numbers cannot be reproduced from this repository alone.
Unit, integration and property-based tests (`tests/`) check that the code does what it claims on small synthetic
inputs; they do not validate predictive performance on real assay data.
