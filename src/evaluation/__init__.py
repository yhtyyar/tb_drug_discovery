"""Evaluation metrics, cross-validation, and uncertainty quantification.

This package provides:
- Standard ML metrics (ROC-AUC, PR-AUC, R², RMSE, BEDROC, EF, etc.)
- Cross-validation utilities with scaffold-aware splits
- Uncertainty quantification: conformal prediction, MC-Dropout, ensemble
- Generation quality metrics (validity, novelty, QED, SA, diversity)
- Data drift detection
"""

from .conformal_prediction import ClassificationConformalPredictor, ConformalPredictor
from .cross_validation import cross_validate_model, nested_cross_validation
from .drift_detector import DescriptorDriftDetector
from .generation_metrics import (
    compute_novelty,
    compute_validity,
    evaluate_generation,
    filter_pains,
)
from .metrics import (
    calculate_bedroc,
    calculate_classification_metrics,
    calculate_enrichment_factor,
    calculate_metrics,
    get_precision_recall_curve,
    get_roc_curve,
)

try:
    from .uncertainty import (
        DeepEnsemble,
        MCDropout,
        TemperatureScaling,
        create_uncertainty_estimator,
        evaluate_uncertainty_quality,
    )

    _HAS_UNCERTAINTY = True
except ImportError:
    _HAS_UNCERTAINTY = False

__all__ = [
    "ClassificationConformalPredictor",
    # Uncertainty
    "ConformalPredictor",
    "DescriptorDriftDetector",
    "calculate_bedroc",
    "calculate_classification_metrics",
    "calculate_enrichment_factor",
    # Metrics
    "calculate_metrics",
    "compute_novelty",
    "compute_validity",
    # Cross-validation
    "cross_validate_model",
    # Generation metrics
    "evaluate_generation",
    "filter_pains",
    "get_precision_recall_curve",
    "get_roc_curve",
    "nested_cross_validation",
]
