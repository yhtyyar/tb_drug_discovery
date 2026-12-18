"""Machine learning models for drug discovery.

This package provides:
- QSAR models (Random Forest, XGBoost, LightGBM)
- Ensemble methods (Voting, Stacking, Blending)
- Hyperparameter optimization with Optuna

Classes:
    QSARModel: Random Forest based QSAR model
    VotingEnsemble: Voting ensemble of multiple models
    StackingEnsemble: Stacking ensemble with meta-learner
    BlendingEnsemble: Blending ensemble with holdout
    QSAROptimizer: Hyperparameter optimization for QSAR
"""

from .active_learning import UCB, ActiveLearner, ExpectedImprovement, MaxEntropy, ThompsonSampling
from .applicability_domain import BoundingBoxAD, EnsembleAD, LeverageAD
from .calibration import QSARCalibrator
from .multitask_qsar import (
    DEFAULT_TARGETS,
    TB_TARGETS,
    MultiTaskConfig,
    MultiTaskQSAR,
    MultiTaskQSARSklearn,
    create_multitask_model,
    evaluate_multitask,
)
from .qsar_model import QSARModel

try:
    from .chemberta import ChemBERTaFeaturizer, ChemBERTaQSAR, compare_representations

    _HAS_CHEMBERTA = True
except ImportError:
    _HAS_CHEMBERTA = False
from .ensemble import (
    BlendingEnsemble,
    StackingEnsemble,
    VotingEnsemble,
    create_ensemble,
    train_best_ensemble,
)
from .hyperopt import (
    GNNOptimizer,
    OptimizationConfig,
    QSAROptimizer,
    run_full_optimization,
)

__all__ = [
    "DEFAULT_TARGETS",
    "TB_TARGETS",
    "UCB",
    "ActiveLearner",
    "BlendingEnsemble",
    "BoundingBoxAD",
    "EnsembleAD",
    "ExpectedImprovement",
    "GNNOptimizer",
    "LeverageAD",
    "MaxEntropy",
    "MultiTaskConfig",
    "MultiTaskQSAR",
    "MultiTaskQSARSklearn",
    "OptimizationConfig",
    "QSARCalibrator",
    "QSARModel",
    "QSAROptimizer",
    "StackingEnsemble",
    "ThompsonSampling",
    "VotingEnsemble",
    "create_ensemble",
    "create_multitask_model",
    "evaluate_multitask",
    "run_full_optimization",
    "train_best_ensemble",
]
