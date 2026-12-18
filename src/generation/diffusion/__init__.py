"""Diffusion Models for Molecular Generation.

This module implements diffusion-based generative models for
de novo molecular design, including:
- DDPM: Denoising Diffusion Probabilistic Models
- DDIM: Denoising Diffusion Implicit Models
- EDM: Equivariant Diffusion Models for 3D molecules

Example:
    >>> from src.generation.diffusion import MolecularDiffusion
    >>> model = MolecularDiffusion(latent_dim=256)
    >>> molecules = model.sample(num_samples=100)
"""

from .mol_diffusion import DiffusionConfig, MolecularDiffusion
from .sampler import DDIMSampler, DDPMSampler
from .scheduler import CosineScheduler, LinearScheduler, NoiseScheduler

__all__ = [
    "CosineScheduler",
    "DDIMSampler",
    "DDPMSampler",
    "DiffusionConfig",
    "LinearScheduler",
    "MolecularDiffusion",
    "NoiseScheduler",
]
