"""Molecular generation modules for de novo drug design.

This package provides:
- SMILES VAE for molecular generation
- Diffusion models for molecular generation
- Latent space optimization
- Molecular validity checking
- Property-guided generation

Classes:
    SmilesVAE: Variational Autoencoder for SMILES
    SmilesTokenizer: SMILES string tokenization
    LatentOptimizer: Optimize molecules in latent space
    MoleculeGenerator: High-level generation interface
    MolecularDiffusion: Diffusion model for molecules
"""

from .generator import MoleculeGenerator, calculate_properties, validate_smiles
from .optimizer import LatentOptimizer, PropertyPredictor
from .tokenizer import SmilesTokenizer, create_vocabulary
from .vae import KLAnnealer, SmilesVAE, VAEDecoder, VAEEncoder

# Diffusion models (may not be available if dependencies missing)
try:
    from .diffusion import (
        CosineScheduler,
        DDIMSampler,
        DDPMSampler,
        DiffusionConfig,
        MolecularDiffusion,
        NoiseScheduler,
    )

    HAS_DIFFUSION = True
except ImportError:
    HAS_DIFFUSION = False

__all__ = [
    "KLAnnealer",
    "LatentOptimizer",
    "MoleculeGenerator",
    "PropertyPredictor",
    "SmilesTokenizer",
    "SmilesVAE",
    "VAEDecoder",
    "VAEEncoder",
    "calculate_properties",
    "create_vocabulary",
    "validate_smiles",
]

if HAS_DIFFUSION:
    __all__.extend(
        [
            "CosineScheduler",
            "DDIMSampler",
            "DDPMSampler",
            "DiffusionConfig",
            "MolecularDiffusion",
            "NoiseScheduler",
        ]
    )
