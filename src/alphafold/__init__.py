"""AlphaFold integration for structure prediction.

This module provides:
- Protein structure prediction through a local ColabFold install
- Protein-ligand complex analysis from an existing PDB structure
- Structure analysis and comparison

Example:
    >>> from src.alphafold import LocalAlphaFoldClient, StructureAnalyzer
    >>> client = LocalAlphaFoldClient()  # needs colabfold_batch on PATH
    >>> structure = client.predict_structure(protein_seq)
    >>> analyzer = StructureAnalyzer(structure.pdb_string)
    >>> binding_site = analyzer.find_binding_site()
"""

from .client import AlphaFoldConfig, LocalAlphaFoldClient, PredictionResult
from .complex_prediction import ComplexPredictor
from .structure_analysis import BindingSite, StructureAnalyzer

__all__ = [
    "AlphaFoldConfig",
    "BindingSite",
    "ComplexPredictor",
    "LocalAlphaFoldClient",
    "PredictionResult",
    "StructureAnalyzer",
]
