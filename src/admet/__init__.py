"""src.admet — ADMET property prediction for TB drug candidates.

Endpoints available out of the box (rules on RDKit descriptors):
  Absorption  : aqueous solubility (ESOL)
  Distribution: BBB penetration, plasma protein binding, VD
  Excretion   : half-life (crude MW heuristic)
  Toxicity    : hERG inhibition (physicochemical rule)
  Drug-likeness: Lipinski Ro5, Veber

Endpoints needing a model fit on your own assay data (reported as None and
listed in ADMETResult.unavailable_endpoints until ADMETPredictor.fit_endpoint
is called): Caco-2 permeability, oral bioavailability, CYP450 inhibition
(1A2, 2C9, 2C19, 2D6, 3A4), Ames mutagenicity, hepatotoxicity.

Classes
-------
ADMETPredictor  : unified predictor returning all available endpoints
ADMETResult     : structured dataclass with per-endpoint scores
ADMETFilter     : hard-filter based on configurable thresholds
admet_score     : scalar drug-likeness score over the available endpoints
"""

from .predictor import (
    ADMETFilter,
    ADMETPredictor,
    ADMETResult,
    ADMETThresholds,
    admet_score,
    batch_admet,
)

__all__ = [
    "ADMETFilter",
    "ADMETPredictor",
    "ADMETResult",
    "ADMETThresholds",
    "admet_score",
    "batch_admet",
]
