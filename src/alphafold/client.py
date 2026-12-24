"""Local ColabFold client for protein structure prediction.

``LocalAlphaFoldClient`` shells out to a locally installed ``colabfold_batch``
binary. That install is manual (``pip install colabfold`` + model weights, GPU
strongly recommended) and is deliberately not listed in ``requirements.txt`` or
bundled in the Dockerfiles — without it, ``predict_structure()`` raises
``RuntimeError`` instead of returning a fabricated structure.

There is no remote client: Google's AlphaFold Server (alphafoldserver.com) is a
web-only UI with no public job-submission API, and its ToS forbids automated
use.

The structural-analysis code downstream of a PDB string
(``complex_prediction.py``, ``structure_analysis.py``) is independent of how the
PDB was produced and works on any structure, including docking output.

Example:
    >>> client = LocalAlphaFoldClient()
    >>> result = client.predict_structure(sequence="MKFLILLFNILC...")
    >>> result.save_pdb("output.pdb")
"""

import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger


@dataclass
class AlphaFoldConfig:
    """Configuration for the local ColabFold client.

    Args:
        cache_dir: Directory for caching results.
        timeout: Timeout in seconds for one ``colabfold_batch`` run.
        use_cache: Whether to use cached results.
    """

    cache_dir: str = "data/alphafold_cache"
    timeout: int = 3600
    use_cache: bool = True


@dataclass
class PredictionResult:
    """Result from an AlphaFold structure prediction.

    Args:
        job_id: Unique job identifier.
        sequence: Input protein sequence.
        pdb_string: Predicted structure in PDB format.
        plddt_scores: Per-residue confidence scores.
        pae_matrix: Predicted aligned error matrix.
        metadata: Additional prediction metadata.
    """

    job_id: str
    sequence: str
    pdb_string: str
    plddt_scores: list[float] = field(default_factory=list)
    pae_matrix: list[list[float]] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def save_pdb(self, path: str) -> None:
        """Save structure to PDB file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write(self.pdb_string)
        logger.info(f"Structure saved to {path}")

    def get_mean_plddt(self) -> float:
        """Get mean pLDDT confidence score."""
        if not self.plddt_scores:
            return 0.0
        return sum(self.plddt_scores) / len(self.plddt_scores)

    def get_confident_residues(self, threshold: float = 70.0) -> list[int]:
        """Get indices of residues with high confidence."""
        return [i for i, score in enumerate(self.plddt_scores) if score >= threshold]

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "job_id": self.job_id,
            "sequence": self.sequence,
            "pdb_string": self.pdb_string,
            "plddt_scores": self.plddt_scores,
            "pae_matrix": self.pae_matrix,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PredictionResult":
        """Create from dictionary."""
        return cls(**data)


class LocalAlphaFoldClient:
    """Client for a local AlphaFold/ColabFold installation.

    Runs predictions on local CPU/GPU infrastructure through the
    ``colabfold_batch`` command line tool.

    Args:
        colabfold_path: Path to the ``colabfold_batch`` binary. Defaults to
            looking it up on ``PATH``.
        config: AlphaFoldConfig instance.

    Example:
        >>> client = LocalAlphaFoldClient()
        >>> result = client.predict_structure("MKFLILLFNILC...")
    """

    def __init__(
        self,
        colabfold_path: str | None = None,
        config: AlphaFoldConfig | None = None,
    ):
        self.config = config or AlphaFoldConfig()
        self.colabfold_path = colabfold_path or "colabfold_batch"

        # Setup cache directory
        self.cache_dir = Path(self.config.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Check if ColabFold is available
        self.colabfold_available = self._check_colabfold()
        if not self.colabfold_available:
            logger.warning(
                "ColabFold binary '{}' not found — predict_structure() will "
                "raise. Install it manually (`pip install colabfold` + model "
                "weights) to run predictions.",
                self.colabfold_path,
            )

        logger.info(f"LocalAlphaFoldClient initialized. Cache: {self.cache_dir}")

    def _check_colabfold(self) -> bool:
        """Check if the ColabFold binary is callable."""
        try:
            result = subprocess.run(
                [self.colabfold_path, "--help"],
                capture_output=True,
                timeout=10,
            )
            return result.returncode == 0
        except Exception:
            return False

    def predict_structure(
        self,
        sequence: str,
        name: str = "protein",
        num_models: int = 1,
    ) -> PredictionResult:
        """Predict protein structure from sequence using local ColabFold.

        Args:
            sequence: Amino acid sequence (single letter code).
            name: Name for the prediction job.
            num_models: Number of models to run.

        Returns:
            PredictionResult with predicted structure.

        Raises:
            RuntimeError: If ColabFold is not installed or the run fails.
        """
        if not self.colabfold_available:
            raise RuntimeError(
                f"ColabFold binary '{self.colabfold_path}' not found. Install "
                "ColabFold (`pip install colabfold` + model weights) or pass "
                "colabfold_path=... — this repo has no remote prediction path."
            )

        sequence = self._clean_sequence(sequence)

        # Check cache
        cache_key = self._get_cache_key(sequence, "local_structure")
        if self.config.use_cache:
            cached = self._load_from_cache(cache_key)
            if cached is not None:
                logger.info(f"Loaded structure from cache: {cache_key}")
                return cached

        result = self._run_colabfold(sequence, name, num_models)

        # Cache result
        if self.config.use_cache:
            self._save_to_cache(cache_key, result)

        return result

    def _run_colabfold(
        self,
        sequence: str,
        name: str,
        num_models: int,
    ) -> PredictionResult:
        """Run ColabFold prediction locally."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Write FASTA file
            fasta_path = os.path.join(tmpdir, "input.fasta")
            with open(fasta_path, "w") as f:
                f.write(f">{name}\n{sequence}\n")

            # Run ColabFold
            output_dir = os.path.join(tmpdir, "output")
            os.makedirs(output_dir)

            cmd = [
                self.colabfold_path,
                fasta_path,
                output_dir,
                "--num-models",
                str(num_models),
                "--amber",
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config.timeout,
            )

            if result.returncode != 0:
                raise RuntimeError(f"ColabFold failed: {result.stderr}")

            # Find output PDB
            pdb_files = list(Path(output_dir).glob("*.pdb"))
            if not pdb_files:
                raise RuntimeError("No PDB output found")

            pdb_path = pdb_files[0]
            with open(pdb_path) as f:
                pdb_string = f.read()

            # Parse scores from JSON
            scores_path = Path(output_dir) / f"{name}_scores.json"
            plddt_scores = []
            if scores_path.exists():
                with open(scores_path) as f:
                    scores = json.load(f)
                    plddt_scores = scores.get("plddt", [])

            return PredictionResult(
                job_id=f"local_{name}",
                sequence=sequence,
                pdb_string=pdb_string,
                plddt_scores=plddt_scores,
                metadata={"local": True},
            )

    def _clean_sequence(self, sequence: str) -> str:
        """Clean and validate protein sequence."""
        # Remove whitespace and convert to uppercase
        sequence = "".join(sequence.split()).upper()

        # Validate amino acids
        valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
        invalid = set(sequence) - valid_aa
        if invalid:
            logger.warning(f"Removing invalid characters: {invalid}")
            sequence = "".join(c for c in sequence if c in valid_aa)

        return sequence

    def _get_cache_key(self, content: str, prefix: str) -> str:
        """Generate cache key from content."""
        hash_value = hashlib.md5(content.encode(), usedforsecurity=False).hexdigest()[:16]
        return f"{prefix}_{hash_value}"

    def _save_to_cache(self, key: str, result: PredictionResult) -> None:
        """Save result to cache."""
        cache_path = self.cache_dir / f"{key}.json"
        with open(cache_path, "w") as f:
            json.dump(result.to_dict(), f)

        # Also save PDB file
        pdb_path = self.cache_dir / f"{key}.pdb"
        with open(pdb_path, "w") as f:
            f.write(result.pdb_string)

        logger.debug(f"Cached result: {key}")

    def _load_from_cache(self, key: str) -> PredictionResult | None:
        """Load result from cache."""
        cache_path = self.cache_dir / f"{key}.json"
        if not cache_path.exists():
            return None

        try:
            with open(cache_path) as f:
                data = json.load(f)
            return PredictionResult.from_dict(data)
        except Exception as e:
            logger.warning(f"Failed to load cache: {e}")
            return None

    def clear_cache(self) -> None:
        """Clear all cached results."""
        import shutil

        shutil.rmtree(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Cache cleared")

    def get_cached_results(self) -> list[str]:
        """List all cached result keys."""
        return [p.stem for p in self.cache_dir.glob("*.json")]
