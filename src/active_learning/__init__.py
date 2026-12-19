"""Active Learning for efficient drug discovery.

This module provides active learning strategies for selecting
the most informative compounds for experimental testing.

Strategies:
- Uncertainty sampling
- Query-by-committee
- Expected improvement
- Batch mode active learning

Example:
    >>> from src.active_learning import ActiveLearner, UncertaintySampling
    >>> strategy = UncertaintySampling(model)
    >>> next_compounds = strategy.select(candidates, n_select=10)
"""

from .learner import ActiveLearner
from .strategies import (
    ActiveLearningStrategy,
    DiversitySampling,
    ExpectedImprovement,
    QueryByCommittee,
    UncertaintySampling,
)

__all__ = [
    "ActiveLearner",
    "ActiveLearningStrategy",
    "DiversitySampling",
    "ExpectedImprovement",
    "QueryByCommittee",
    "UncertaintySampling",
]
