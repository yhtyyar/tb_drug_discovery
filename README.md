# TB Drug Discovery ML Pipeline

**Machine Learning pipeline for Tuberculosis drug discovery targeting InhA enzyme.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://github.com/yhtyyar/tb_drug_discovery/actions/workflows/pytest.yml/badge.svg)](https://github.com/yhtyyar/tb_drug_discovery/actions)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

**Result so far:** a Random Forest QSAR baseline on 341 ChEMBL InhA compounds reaches ROC-AUC **0.94** on a
69-compound hold-out and **0.88 ± 0.03** in 5-fold cross-validation (stored in `models/qsar_metrics.json`;
read the [caveats](#-results) before quoting these numbers). The GNN, generative and docking modules are
implemented and unit-tested, but not trained or validated on real data.

Built solo as a personal project, with AI assistance (Claude). The test suite (468 passed, 5 skipped for missing Vina/OpenBabel, network or a trained VAE; CPU only) passes
locally on Python 3.11, with 54 % coverage (statements + branches). Module-by-module status is in
[Status & Known Limitations](#-status--known-limitations); the pipeline design is in
[docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## 🎯 Project Overview

This project implements:
- **QSAR Modeling**: Random Forest baseline for activity prediction
- **Graph Neural Networks**: GCN/MPNN for molecular property prediction
- **Molecular Docking**: AutoDock Vina integration for binding analysis
- **Generative Models**: VAE, Conditional VAE and Diffusion models for molecular design
- **Structure Prediction**: local ColabFold client plus PDB structure and
  protein-ligand interaction analysis (ColabFold is installed separately)
- **ADMET**: rule-based absorption/distribution/toxicity filters; the
  fingerprint endpoints need your own assay data (see limitations)
- **Active Learning, Multi-task QSAR, Knowledge Graph**: exploratory
  modules, see limitations

## 📊 Results

QSAR baseline (`scripts/train_qsar.py`): Random Forest (100 trees), 23 RDKit descriptors, active = pIC50 ≥ 6.0,
341 compounds (272 train / 69 hold-out), seed 42. Values are read from `models/qsar_metrics.json`.

| Metric | Hold-out (n = 69) | 5-fold CV on train (n = 272) |
|---|---|---|
| ROC-AUC | 0.941 | 0.880 ± 0.031 |
| Accuracy | 0.855 | 0.820 ± 0.047 |
| Precision | 0.781 | 0.821 ± 0.043 |
| Recall | 0.893 | 0.711 ± 0.090 |
| F1 | 0.833 | 0.761 ± 0.068 |

![Hold-out confusion matrix and top descriptors](docs/img/qsar_results.png)

*(regenerate with `python scripts/plot_qsar_results.py`)*

**Caveats.** This is a small dataset and a single stored run. The ChEMBL table behind it is not committed, so the
numbers cannot be reproduced from this repository alone. The metrics file does not record the split strategy; the
272/69 sizes match a stratified random 80/20 split, which is more optimistic than the scaffold split the script uses
by default. Targets for the other models (GNN ROC-AUC > 0.80, generation validity > 90%) are not yet backed by results.

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yhtyyar/tb_drug_discovery.git
cd tb_drug_discovery

# Create conda environment
conda create -n tb_discovery python=3.10 -y
conda activate tb_discovery

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "from rdkit import Chem; print('✅ RDKit OK')"
```

### Run QSAR Training

```bash
# Train QSAR model
python scripts/train_qsar.py

# Or use Jupyter notebook
jupyter notebook notebooks/03_qsar_training.ipynb
```

## 📁 Project Structure

```
tb_drug_discovery/
├── src/                    # Source code
│   ├── data/              # Data loading and processing
│   ├── models/            # ML models (QSAR, GNN, VAE)
│   ├── docking/           # Molecular docking
│   ├── evaluation/        # Metrics and validation
│   └── utils/             # Utilities
├── notebooks/             # Jupyter notebooks
├── data/                  # Data files
│   ├── raw/              # Original data
│   └── processed/        # Cleaned data
├── models/                # Trained models
├── results/               # Results and figures
├── tests/                 # Unit tests
├── scripts/               # CLI scripts
└── config/                # Configuration files
```

## 📈 Status & Known Limitations

Honest status per module — checked by running the code, not by reading its
docstrings. "Verified" means tests pass and the logic was manually traced;
it does not mean the model has been validated on a real, published dataset
end-to-end (see the data note below).

Code that could not work was deleted rather than shipped behind a warning: the
REINFORCE fine-tuner that never updated any weights, and the AlphaFold Server
remote client that targeted an API which does not exist publicly. The ADMET
endpoints that used to answer from a model fit on random labels now refuse to
answer at all.

| Module | Status | Notes |
|---|---|---|
| QSAR (RandomForest) | ✅ Working | Scaffold-split, calibration, applicability domain, SHAP — all real |
| Scaffold split, cross-validation, conformal prediction | ✅ Working | Verified against literature formulas (OECD Williams plot, split conformal quantile) |
| Active learning (uncertainty/QBC/diversity sampling) | ✅ Working | |
| Molecular docking (AutoDock Vina) | ⚠️ Real code, external deps required | Genuinely shells out to `vina`/`obabel`, but neither binary is installed by `requirements.txt` or the Dockerfiles — install them manually first |
| GNN (GCN/GAT/MPNN/AttentiveFP), Diffusion (DDPM/DDIM) | ⚠️ Real architecture, untrained | Correct PyTorch implementations, but no trained checkpoint ships with this repo |
| Bayesian optimization | ✅ Working | From-scratch GP + UCB/EI/PI, verified |
| Multi-task QSAR (shared MLP encoder) | ✅ Working | Fixed 2026-07: encoder backprop previously only updated single-layer configs |
| Conditional VAE / REINVENT-style fine-tuning | ⚠️ Prototype | Latent-space policy-gradient fine-tuning is a simplified NES-style approximation, not full sequence-level RL through the decoder |
| ADMET predictor | ⚠️ Rules only, ML endpoints need data | Lipinski/Veber, ESOL solubility, BBB and hERG rules are real and always returned. Ames/hepatotoxicity/Caco2/bioavailability/CYP have no trained weights here: they come back as `null`, are listed in `result.unavailable_endpoints` and are excluded from the composite score, until `fit_endpoint()` is called with real assay data. `ppb_fraction`, `vd` and `half_life_log_h` are one-line physicochemical heuristics, not fitted models |
| AlphaFold client (local/ColabFold) | ⚠️ Real code, external deps required | Shells out to `colabfold_batch`; needs a manual ColabFold + model-weights install, not bundled. Without the binary `predict_structure()` raises instead of returning anything |
| Protein-ligand interaction analysis | ✅ Working | Runs on any complex PDB (docking output, PDB entry); contacts, H-bonds, hydrophobic/salt-bridge detection, docking comparison |
| Knowledge graph (TransE/RotatE) | ⚠️ Real algorithm, toy data | Correct embedding training, but only ~12 hand-typed entities — not backed by ChEMBL/DrugBank ingestion |

**No dataset is committed to this repo** (`data/raw/`, `data/processed/` are
empty). Any headline metric you see referenced in old commit messages was
produced by a local run against data that was never checked in and cannot
currently be reproduced from this repo alone.

## 🔧 Available Commands

```bash
# Phase 1: QSAR
python scripts/download_data.py                    # Download ChEMBL data
python scripts/train_qsar.py --data data.csv      # Train QSAR model

# Phase 2: Docking
python scripts/run_docking.py --target InhA --compounds compounds.csv

# Phase 3: GNN
python scripts/train_gnn.py --data data.csv --model gat

# Phase 4: Generation
python scripts/train_vae.py --data data.csv --generate 100
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

Install CPU `torch` (`pip install "torch<2.10" --index-url https://download.pytorch.org/whl/cpu`) before
`requirements.txt` if you do not need a GPU. Tests that need external tools (AutoDock Vina, Open Babel) or the
network are skipped with a reason. Coverage is about 54 %: the core QSAR/data/evaluation code is well covered,
the exploratory modules much less (`src/pipeline`, `src/utils` are at 0 %).

## 🌐 API

```bash
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Models are loaded from paths configured **on the server**, never from a request body (request models reject
unknown fields, so a client-supplied `model_path` is a 422). Configuration via environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `TB_QSAR_MODEL_PATH` | `models/qsar_model.pkl` | QSAR model used by `/predict/activity`, `/predict/batch`, `/model/info` |
| `TB_MULTITASK_MODEL_PATH` | `models/multitask/multitask_qsar.joblib` | model used by `/predict/multitask` |
| `TB_CORS_ORIGINS` | empty (no cross-origin access) | comma-separated list of allowed origins |

Models are joblib/pickle files: only load files you trained yourself. The API has no authentication — do not
expose it to untrusted networks as is.

## ✅ CI

`.github/workflows/pytest.yml` runs on push/PR to `main` and `dev` (no scheduled runs). Every step can fail the job:
`ruff check`, `ruff format --check`, `mypy` (scope and settings in `pyproject.toml`: API, data, evaluation, models,
GNN base model and ensemble; the exploratory modules are not type-checked yet), `pytest` on Python 3.10–3.12 with a
50 % coverage floor, the Hypothesis property tests, and `bandit` (medium+ severity; the few accepted findings carry a
`# nosec` with the reason next to it).

## 📚 Documentation

- [docs/METHODOLOGY.md](docs/METHODOLOGY.md) — what the pipeline does and why
- [docs/SETUP.md](docs/SETUP.md) — installation
- [docs/USAGE_GUIDE.md](docs/USAGE_GUIDE.md) — usage examples

## 🤝 Contributing

See `CONTRIBUTING.md` for contribution guidelines.

## 📄 License

This project is licensed under the MIT License - see the `LICENSE` file for details.

## 📖 Citation

If you use this code in your research, please cite:

```bibtex
@software{tb_drug_discovery,
  title = {TB Drug Discovery ML Pipeline},
  author = {Kadyrov, Yhtyyar},
  year = {2025},
  url = {https://github.com/yhtyyar/tb_drug_discovery}
}
```

## 👤 Author

Yhtyyar Kadyrov — personal ML portfolio project, developed alongside an
unrelated organic chemistry PhD (benzisothiazole-2,2-dioxide synthesis).
Not part of that dissertation's formal body of work.

---

**Version:** 0.2.0 — see [Status & Known Limitations](#-status--known-limitations) for what's actually working.
