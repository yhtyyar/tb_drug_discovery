"""Molecular docking modules for TB drug discovery.

This package provides tools for:
- AutoDock Vina integration
- Protein structure preparation
- Batch docking workflows
- Result analysis

Classes:
    VinaDocker: AutoDock Vina interface
    ProteinPreparator: Protein preparation utilities
"""

from src.docking.protein_prep import TB_TARGETS, ProteinPreparator, prepare_tb_target
from src.docking.vina_docker import DockingResult, VinaDocker, run_docking_pipeline

__all__ = [
    "TB_TARGETS",
    "DockingResult",
    "ProteinPreparator",
    "VinaDocker",
    "prepare_tb_target",
    "run_docking_pipeline",
]
