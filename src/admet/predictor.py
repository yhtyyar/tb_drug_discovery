"""ADMET property predictors using RDKit-computable descriptors.

Each endpoint is modelled independently:
  - Rule-based estimates from physicochemical properties (Lipinski, Veber,
    ESOL solubility, BBB and hERG rules). These work out of the box.
  - ML endpoints (Random Forest on Morgan fingerprints): Ames, hepatotoxicity,
    Caco-2, oral bioavailability and the five CYP isoforms. No trained weights
    ship with this repo, so these endpoints are *unavailable* until
    ``ADMETPredictor.fit_endpoint()`` is called with real assay data. An
    unavailable endpoint is reported as ``None`` and listed in
    ``ADMETResult.unavailable_endpoints``; it is never guessed.

All predictors expose a common interface:
    predict(smiles: str) -> ADMETResult
    predict_batch(smiles_list) -> list[ADMETResult]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Physicochemical helpers (pure RDKit, no ML)
# ---------------------------------------------------------------------------


def _rdkit_props(smiles: str) -> dict[str, float] | None:
    """Compute a set of physicochemical descriptors for one SMILES."""
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return {
            "mw": Descriptors.MolWt(mol),
            "logp": Descriptors.MolLogP(mol),
            "hbd": rdMolDescriptors.CalcNumHBD(mol),
            "hba": rdMolDescriptors.CalcNumHBA(mol),
            "tpsa": Descriptors.TPSA(mol),
            "rot_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
            "rings": rdMolDescriptors.CalcNumRings(mol),
            "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
            "heavy_atoms": mol.GetNumHeavyAtoms(),
            "frac_csp3": rdMolDescriptors.CalcFractionCSP3(mol),
            "qed": _safe_qed(mol),
        }
    except ImportError:
        return None


def _safe_qed(mol: Any) -> float:
    try:
        from rdkit.Chem import QED

        return QED.qed(mol)
    except Exception:
        return 0.5


def _morgan_fp(smiles: str, n_bits: int = 1024) -> NDArray:
    try:
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(n_bits, dtype=np.float32)
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
        return gen.GetFingerprintAsNumPy(mol).astype(np.float32)
    except ImportError:
        return np.zeros(n_bits, dtype=np.float32)


# ---------------------------------------------------------------------------
# Rule-based endpoints (deterministic)
# ---------------------------------------------------------------------------


def predict_lipinski(props: dict[str, float]) -> dict[str, bool]:
    """Lipinski Ro5 + extended rules (Veber, Pfizer 3/75)."""
    mw, logp, hbd, hba = props["mw"], props["logp"], props["hbd"], props["hba"]
    tpsa, rot = props["tpsa"], props["rot_bonds"]
    return {
        "ro5_pass": mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10,
        "veber_pass": rot <= 10 and tpsa <= 140,
        "pfizer_cns": logp < 3 and tpsa < 75,
        "leadlike": mw <= 350 and logp <= 3.5 and hbd <= 3 and hba <= 7,
    }


def predict_solubility_esol(smiles: str, props: dict[str, float]) -> float:
    """ESOL model (Delaney 2004): log S (mol/L) from MW, logP, rot bonds, aromatic rings."""
    logp = props["logp"]
    mw = props["mw"]
    rot = props["rot_bonds"]
    ap = props["aromatic_rings"]
    # ESOL equation
    log_s = 0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rot - 0.74 * ap
    return float(log_s)


def predict_bbb_rule(props: dict[str, float]) -> float:
    """BBB penetration probability from physicochemical rules (Clark 1999).

    High BBB: logP 1-3, MW < 400, TPSA < 90, HBD ≤ 3
    Returns probability in [0, 1].
    """
    score = 0.0
    n = 5.0
    if 1 <= props["logp"] <= 3:
        score += 1
    if props["mw"] < 400:
        score += 1
    if props["tpsa"] < 90:
        score += 1
    if props["hbd"] <= 3:
        score += 1
    if props["rot_bonds"] <= 8:
        score += 1
    return score / n


def predict_herg_rule(props: dict[str, float]) -> float:
    """hERG inhibition risk from physicochemical flags.

    High risk: logP > 3.7 AND basic nitrogen AND MW > 300
    Returns probability in [0, 1].
    """
    risk = 0.0
    if props["logp"] > 3.7:
        risk += 0.3
    if props["mw"] > 300:
        risk += 0.2
    if props["hba"] > 5:
        risk += 0.2
    if props["aromatic_rings"] >= 2:
        risk += 0.15
    if props["tpsa"] < 75:
        risk += 0.15
    return min(risk, 1.0)


# ---------------------------------------------------------------------------
# ML-based endpoint models (RF on Morgan FP)
# ---------------------------------------------------------------------------


class _EndpointModel:
    """RF endpoint that must be fit on real data via fit(X, y) before use.

    No weights ship with this repo, so an endpoint is unavailable until
    ``fit()`` is called. ``predict()`` on an unfitted endpoint raises instead
    of inventing a number; callers use ``is_fitted`` to decide.
    """

    def __init__(self, name: str, task: str = "classification", n_bits: int = 1024) -> None:
        self.name = name
        self.task = task  # 'classification' | 'regression'
        self.n_bits = n_bits
        self._model: Any | None = None
        self.is_fitted: bool = False

    def fit(self, X: NDArray, y: NDArray) -> None:
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        if self.task == "classification":
            self._model = RandomForestClassifier(
                n_estimators=100, max_depth=None, random_state=42, n_jobs=-1
            )
        else:
            self._model = RandomForestRegressor(
                n_estimators=100, max_depth=None, random_state=42, n_jobs=-1
            )
        self._model.fit(X, y)
        self.is_fitted = True

    def predict(self, fp: NDArray) -> float:
        if not self.is_fitted:
            raise RuntimeError(
                f"ADMET endpoint '{self.name}' has no trained model. Call "
                f"ADMETPredictor.fit_endpoint('{self.name}', smiles, y) with "
                "real assay data first."
            )
        fp2d = fp.reshape(1, -1)
        if self.task == "classification":
            return float(self._model.predict_proba(fp2d)[0, 1])
        else:
            return float(self._model.predict(fp2d)[0])


# ---------------------------------------------------------------------------
# ADMETResult
# ---------------------------------------------------------------------------


@dataclass
class ADMETResult:
    """ADMET endpoints for one compound.

    Endpoints typed ``float | None`` need a model fit on real assay data;
    ``None`` means "not predicted" (see ``unavailable_endpoints``), never
    "predicted as zero".
    """

    smiles: str

    # Absorption
    solubility_log_s: float = 0.0
    caco2_permeability: float | None = None  # probability high permeability (ML)
    oral_bioavailability: float | None = None  # ML

    # Distribution
    bbb_penetration: float = 0.5
    ppb_fraction: float = 0.9  # plasma protein binding (fraction)
    vd: float = 0.5  # volume of distribution (L/kg, log-scale)

    # Metabolism (ML)
    cyp1a2_inhibition: float | None = None
    cyp2c9_inhibition: float | None = None
    cyp2c19_inhibition: float | None = None
    cyp2d6_inhibition: float | None = None
    cyp3a4_inhibition: float | None = None

    # Excretion
    half_life_log_h: float = 0.0  # log10(half-life in hours)

    # Toxicity
    herg_inhibition: float = 0.0  # rule-based, blended with ML once fitted
    ames_mutagenicity: float | None = None  # ML
    hepatotoxicity: float | None = None  # ML

    # Drug-likeness
    qed: float = 0.5
    lipinski_pass: bool = True
    veber_pass: bool = True

    # Overall
    admet_score: float = 0.5  # composite over available endpoints (higher = better)

    # ML endpoints with no trained model, reported as None above — see
    # ADMETPredictor.fit_endpoint().
    unavailable_endpoints: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        import dataclasses

        return dataclasses.asdict(self)

    def cyp_inhibition(self) -> dict[str, float]:
        """CYP isoforms with a prediction, by name (unavailable ones omitted)."""
        values = {
            "cyp1a2": self.cyp1a2_inhibition,
            "cyp2c9": self.cyp2c9_inhibition,
            "cyp2c19": self.cyp2c19_inhibition,
            "cyp2d6": self.cyp2d6_inhibition,
            "cyp3a4": self.cyp3a4_inhibition,
        }
        return {k: v for k, v in values.items() if v is not None}

    def flag_concerns(self) -> list[str]:
        """Return list of human-readable ADMET concerns.

        Endpoints without a prediction raise no concern — absence of a value
        is not evidence of safety, so check ``unavailable_endpoints`` too.
        """
        concerns = []
        if self.herg_inhibition > 0.5:
            concerns.append(f"hERG inhibition risk: {self.herg_inhibition:.2f}")
        if self.ames_mutagenicity is not None and self.ames_mutagenicity > 0.5:
            concerns.append(f"Ames mutagenicity risk: {self.ames_mutagenicity:.2f}")
        if self.hepatotoxicity is not None and self.hepatotoxicity > 0.5:
            concerns.append(f"Hepatotoxicity risk: {self.hepatotoxicity:.2f}")
        if self.solubility_log_s < -6:
            concerns.append(f"Poor solubility: logS={self.solubility_log_s:.2f}")
        if not self.lipinski_pass:
            concerns.append("Fails Lipinski Ro5")
        if self.bbb_penetration < 0.3:
            concerns.append(f"Low BBB penetration: {self.bbb_penetration:.2f}")
        cyp = self.cyp_inhibition()
        n_cyp = sum(v > 0.5 for v in cyp.values())
        if n_cyp >= 2:
            concerns.append(f"CYP inhibition: {n_cyp}/{len(cyp)} isoforms at risk")
        return concerns


# ---------------------------------------------------------------------------
# ADMETThresholds
# ---------------------------------------------------------------------------


@dataclass
class ADMETThresholds:
    """Hard-filter thresholds — compounds failing any are rejected."""

    max_herg: float = 0.7
    max_ames: float = 0.7
    max_hepatotox: float = 0.7
    min_solubility_log_s: float = -7.0
    min_oral_bioavailability: float = 0.2
    require_lipinski: bool = False
    max_cyp_inhibitions: int = 3  # max CYP isoforms inhibited simultaneously


# ---------------------------------------------------------------------------
# ADMETPredictor
# ---------------------------------------------------------------------------


class ADMETPredictor:
    """Unified ADMET predictor.

    All ML endpoints use Morgan fingerprints (2048 bits).
    Rule-based endpoints use RDKit physicochemical descriptors.

    Out of the box only the rule-based endpoints are available: Lipinski/Veber,
    ESOL solubility, the BBB rule and the hERG physicochemical rule. The ML
    endpoints (Ames, hepatotoxicity, Caco2, oral bioavailability, the 5 CYP
    isoforms, and the ML half of hERG) have no trained weights in this repo;
    they stay ``None`` and are listed in ``result.unavailable_endpoints`` until
    you call ``fit_endpoint(name, smiles, y)`` with real assay data.

    Usage
    -----
    predictor = ADMETPredictor()
    result = predictor.predict("CC(=O)Oc1ccccc1C(=O)O")
    print(result.herg_inhibition, result.admet_score, result.unavailable_endpoints)
    """

    FP_BITS = 2048
    CYP_ISOFORMS: ClassVar[list[str]] = ["cyp1a2", "cyp2c9", "cyp2c19", "cyp2d6", "cyp3a4"]

    def __init__(self) -> None:
        self._cyp_models: dict[str, _EndpointModel] = {
            iso: _EndpointModel(iso, task="classification", n_bits=self.FP_BITS)
            for iso in self.CYP_ISOFORMS
        }
        self._herg_model = _EndpointModel("herg", task="classification", n_bits=self.FP_BITS)
        self._ames_model = _EndpointModel("ames", task="classification", n_bits=self.FP_BITS)
        self._hepatotox_model = _EndpointModel("hepatotox", "classification", self.FP_BITS)
        self._caco2_model = _EndpointModel("caco2", task="classification", n_bits=self.FP_BITS)
        self._bioavail_model = _EndpointModel("bioavail", "classification", self.FP_BITS)

    def _ml_models(self) -> dict[str, _EndpointModel]:
        return {
            "herg": self._herg_model,
            "ames": self._ames_model,
            "hepatotox": self._hepatotox_model,
            "caco2": self._caco2_model,
            "bioavail": self._bioavail_model,
            **self._cyp_models,
        }

    @staticmethod
    def _predict_or_none(model: _EndpointModel, fp: NDArray) -> float | None:
        """Prediction from a fitted endpoint, or None when it has no model."""
        return model.predict(fp) if model.is_fitted else None

    def predict(self, smiles: str) -> ADMETResult:
        props = _rdkit_props(smiles)
        if props is None:
            return ADMETResult(
                smiles=smiles,
                unavailable_endpoints=sorted(self._ml_models()),
            )

        fp = _morgan_fp(smiles, n_bits=self.FP_BITS)
        rules = predict_lipinski(props)
        log_s = predict_solubility_esol(smiles, props)
        bbb = predict_bbb_rule(props)
        herg_rule = predict_herg_rule(props)

        # ML predictions — None where the endpoint has never been fitted
        herg_ml = self._predict_or_none(self._herg_model, fp)
        ames = self._predict_or_none(self._ames_model, fp)
        hepatotox = self._predict_or_none(self._hepatotox_model, fp)
        caco2 = self._predict_or_none(self._caco2_model, fp)
        bioavail = self._predict_or_none(self._bioavail_model, fp)
        cyp = {iso: self._predict_or_none(self._cyp_models[iso], fp) for iso in self.CYP_ISOFORMS}

        # hERG: rule-based estimate, blended 50/50 with the ML model if fitted
        herg_final = herg_rule if herg_ml is None else 0.5 * herg_rule + 0.5 * herg_ml

        result = ADMETResult(
            smiles=smiles,
            solubility_log_s=log_s,
            caco2_permeability=caco2,
            oral_bioavailability=bioavail,
            bbb_penetration=bbb,
            ppb_fraction=min(0.98, max(0.5, 1.0 - props["tpsa"] / 300)),
            vd=float(np.clip(props["logp"] * 0.3, -1, 2)),
            cyp1a2_inhibition=cyp["cyp1a2"],
            cyp2c9_inhibition=cyp["cyp2c9"],
            cyp2c19_inhibition=cyp["cyp2c19"],
            cyp2d6_inhibition=cyp["cyp2d6"],
            cyp3a4_inhibition=cyp["cyp3a4"],
            half_life_log_h=float(np.clip(props["mw"] / 200 - 1, -1, 2)),
            herg_inhibition=herg_final,
            ames_mutagenicity=ames,
            hepatotoxicity=hepatotox,
            qed=props["qed"],
            lipinski_pass=rules["ro5_pass"],
            veber_pass=rules["veber_pass"],
        )
        result.unavailable_endpoints = sorted(
            name for name, model in self._ml_models().items() if not model.is_fitted
        )
        result.admet_score = admet_score(result)
        return result

    def predict_batch(self, smiles_list: list[str]) -> list[ADMETResult]:
        return [self.predict(smi) for smi in smiles_list]

    def fit_endpoint(self, endpoint: str, smiles_list: list[str], y: NDArray) -> None:
        """Fit a specific endpoint on labelled data.

        Parameters
        ----------
        endpoint : one of 'herg', 'ames', 'hepatotox', 'caco2', 'bioavail',
                   or a CYP isoform name
        """
        X = np.stack([_morgan_fp(s, n_bits=self.FP_BITS) for s in smiles_list])
        model_map = self._ml_models()
        if endpoint not in model_map:
            raise ValueError(f"Unknown endpoint: {endpoint}. Choose from {list(model_map)}")
        model_map[endpoint].fit(X, y)
        logger.info("Fitted ADMET endpoint '%s' on %d samples", endpoint, len(smiles_list))


# ---------------------------------------------------------------------------
# ADMETFilter
# ---------------------------------------------------------------------------


class ADMETFilter:
    """Apply hard-threshold ADMET filters to a list of compounds.

    A threshold on an unavailable endpoint (``None``) cannot be evaluated, so
    it is skipped and logged: passing this filter is not a toxicity clearance.
    """

    def __init__(
        self,
        predictor: ADMETPredictor | None = None,
        thresholds: ADMETThresholds | None = None,
    ) -> None:
        self.predictor = predictor or ADMETPredictor()
        self.thresholds = thresholds or ADMETThresholds()

    def filter(self, smiles_list: list[str]) -> tuple[list[str], list[ADMETResult], list[str]]:
        """Filter compounds by ADMET criteria.

        Returns
        -------
        passed   : SMILES that passed all filters
        results  : ADMETResult for each input SMILES
        reasons  : failure reason (empty string = passed)
        """
        passed = []
        results = []
        reasons = []
        skipped: set[str] = set()
        t = self.thresholds

        for smi in smiles_list:
            res = self.predictor.predict(smi)
            results.append(res)
            skipped.update(res.unavailable_endpoints)

            fail_reasons = []
            if res.herg_inhibition > t.max_herg:
                fail_reasons.append(f"hERG>{t.max_herg:.2f}")
            if res.ames_mutagenicity is not None and res.ames_mutagenicity > t.max_ames:
                fail_reasons.append(f"Ames>{t.max_ames:.2f}")
            if res.hepatotoxicity is not None and res.hepatotoxicity > t.max_hepatotox:
                fail_reasons.append(f"hepatotox>{t.max_hepatotox:.2f}")
            if res.solubility_log_s < t.min_solubility_log_s:
                fail_reasons.append(f"logS<{t.min_solubility_log_s}")
            if (
                res.oral_bioavailability is not None
                and res.oral_bioavailability < t.min_oral_bioavailability
            ):
                fail_reasons.append(f"bioavail<{t.min_oral_bioavailability:.2f}")
            if t.require_lipinski and not res.lipinski_pass:
                fail_reasons.append("Lipinski_fail")

            n_cyp = sum(v > 0.5 for v in res.cyp_inhibition().values())
            if n_cyp > t.max_cyp_inhibitions:
                fail_reasons.append(f"CYP_inhibitions={n_cyp}")

            reason = "; ".join(fail_reasons)
            reasons.append(reason)
            if not fail_reasons:
                passed.append(smi)

        if skipped:
            logger.warning(
                "ADMET filter skipped thresholds on endpoints without a "
                "trained model: %s. Passing this filter is not a safety check "
                "for them.",
                ", ".join(sorted(skipped)),
            )

        return passed, results, reasons


# ---------------------------------------------------------------------------
# Composite ADMET score
# ---------------------------------------------------------------------------

_SCORE_WEIGHTS = {
    "qed": 0.25,
    "solubility": 0.15,
    "bbb": 0.10,
    "bioavail": 0.15,
    "herg_safe": 0.15,
    "ames_safe": 0.10,
    "hepatotox_safe": 0.10,
}


def admet_score(result: ADMETResult) -> float:
    """Composite ADMET score in [0, 1] (higher = better drug candidate).

    Weights reflect relative importance for oral TB drugs. Endpoints without
    a prediction are left out and the remaining weights are renormalised, so
    the score only ever mixes values that exist. With the endpoints that ship
    unfitted, that means QED, ESOL solubility, the BBB rule and the hERG rule.
    """
    sol_norm = float(np.clip((result.solubility_log_s + 7) / 5, 0, 1))
    components: list[tuple[str, float | None]] = [
        ("qed", result.qed),
        ("solubility", sol_norm),
        ("bbb", result.bbb_penetration),
        ("bioavail", result.oral_bioavailability),
        ("herg_safe", 1 - result.herg_inhibition),
        ("ames_safe", None if result.ames_mutagenicity is None else 1 - result.ames_mutagenicity),
        ("hepatotox_safe", None if result.hepatotoxicity is None else 1 - result.hepatotoxicity),
    ]
    available = [(_SCORE_WEIGHTS[name], value) for name, value in components if value is not None]
    total_weight = sum(weight for weight, _ in available)
    if total_weight == 0:
        return 0.0
    score = sum(weight * value for weight, value in available) / total_weight
    return float(np.clip(score, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Batch convenience
# ---------------------------------------------------------------------------


def batch_admet(smiles_list: list[str]) -> list[dict[str, Any]]:
    """Run ADMET prediction on a list of SMILES. Returns list of dicts."""
    predictor = ADMETPredictor()
    return [predictor.predict(s).to_dict() for s in smiles_list]
