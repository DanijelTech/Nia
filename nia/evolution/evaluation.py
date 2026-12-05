"""Fitness evaluation for the mechanism evolution loop.

The total is a selection heuristic, not a truth metric.  It deliberately gives
falsification survival, structural explanatory depth and validity coverage
substantial weight, so a prediction-only mechanism cannot dominate.  The
built-in evaluator works on tabular data with a named target and an explicit
input set.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ..core.mechanism import Mechanism
from ..research.falsification import falsify_against_data
from .genome import MechanismGenome

if TYPE_CHECKING:
    from .archive import EvolutionArchive


@dataclass(frozen=True)
class EvolutionTerms:
    prediction: float
    complexity: float
    falsification: float
    explanatory_depth: float
    validity_coverage: float
    novelty: float
    total: float

    def to_dict(self) -> dict[str, float]:
        return {
            "prediction": self.prediction,
            "complexity": self.complexity,
            "falsification": self.falsification,
            "explanatory_depth": self.explanatory_depth,
            "validity_coverage": self.validity_coverage,
            "novelty": self.novelty,
            "total": self.total,
        }


@dataclass
class EvolutionEvaluation:
    genome_id: str
    terms: EvolutionTerms
    passed_falsification: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome_id": self.genome_id,
            "terms": self.terms.to_dict(),
            "passed_falsification": self.passed_falsification,
            "notes": list(self.notes),
        }


def structural_explanatory_depth(mechanism: Mechanism) -> float:
    """Explicit structural proxy for explanatory depth, in [0, 1].

    This is not the NIA* depth computed from evidence.  It rewards mechanisms
    that declare causal edges, multiple laws or a derivation, qualitative
    structure, compression and validity conditions.  It is a selection signal,
    not a claim of understanding.
    """
    depth = 0.0
    if mechanism.causal_edges:
        depth += 0.35
    if len(mechanism.laws) > 1 or mechanism.derived_from:
        depth += 0.20
    if mechanism.qualitative_relations:
        depth += 0.15
    if "[compressed]" in mechanism.description:
        depth += 0.10
    if mechanism.validity_conditions:
        depth += 0.20
    return min(depth, 1.0)


def _validity_coverage(mechanism: Mechanism, data: Mapping[str, np.ndarray],
                       indices: np.ndarray) -> tuple[float, int]:
    if not mechanism.validity_conditions:
        return 0.0, len(indices)
    accepted = 0
    for index in indices:
        context = {name: float(values[index]) for name, values in data.items()}
        if all(condition.check(context)
               for condition in mechanism.validity_conditions):
            accepted += 1
    return accepted / max(len(indices), 1), len(indices)


def evaluate_mechanism(
    genome: MechanismGenome,
    data: Mapping[str, np.ndarray],
    output: str,
    *,
    input_names: Sequence[str] | None = None,
    holdout_fraction: float = 0.2,
    threshold: float = 0.5,
    seed: int = 0,
    archive: "EvolutionArchive | None" = None,
    complexity_reference: float = 50.0,
) -> EvolutionEvaluation:
    """Evaluate a mechanism on a held-out split of tabular data."""
    if not 0.0 < holdout_fraction < 1.0:
        raise ValueError("holdout_fraction must lie in (0, 1)")
    if threshold <= 0.0:
        raise ValueError("threshold must be positive")
    if complexity_reference <= 0.0:
        raise ValueError("complexity_reference must be positive")
    if output not in data:
        raise KeyError(f"data has no output column {output!r}")
    columns = [name for name in data if name != output] if input_names is None \
        else list(input_names)
    missing = [name for name in columns if name not in data]
    if missing:
        raise KeyError(f"data lacks input columns {missing}")
    n = len(np.asarray(data[output]))
    if n < 5:
        raise ValueError("evolution evaluation needs at least 5 rows")
    if any(len(np.asarray(data[name])) != n for name in columns):
        raise ValueError("all evaluation columns must have equal length")
    permutation = np.random.default_rng(seed).permutation(n)
    test_size = max(1, int(round(n * holdout_fraction)))
    test_idx = permutation[:test_size]
    notes: list[str] = []
    target = np.asarray(data[output], dtype=float)[test_idx]
    scale = float(np.std(target))
    if scale <= 0.0:
        return _failure(genome, data, output, columns, test_idx,
                        "holdout target has zero variance", complexity_reference,
                        archive)
    predictions = np.empty(test_size, dtype=float)
    for position, row in enumerate(test_idx):
        inputs = {name: float(np.asarray(data[name])[row]) for name in columns}
        try:
            result = genome.mechanism.predict(inputs)
        except ValueError as exc:
            return _failure(genome, data, output, columns, test_idx,
                            f"prediction failed: {exc}", complexity_reference,
                            archive)
        if output not in result.values or not result.valid:
            return _failure(genome, data, output, columns, test_idx,
                            "prediction is missing or outside validity",
                            complexity_reference, archive)
        predictions[position] = float(result.values[output])
    rmse = float(np.sqrt(np.mean((target - predictions) ** 2)))
    prediction_error = rmse / (scale + 1e-12)
    subset = {name: np.asarray(values, dtype=float)[test_idx]
              for name, values in data.items()}
    falsification = falsify_against_data(
        genome.mechanism, subset, output, threshold=threshold,
        error_scale=scale)
    if not falsification.passed:
        notes.append(
            f"holdout falsification failed: "
            f"max normalized error {falsification.max_relative_error:.3g}")
    coverage, checked = _validity_coverage(genome.mechanism, data, test_idx)
    if not genome.mechanism.validity_conditions:
        notes.append("mechanism declares no validity conditions")
    depth = structural_explanatory_depth(genome.mechanism)
    novelty = archive.novelty(genome) if archive is not None else 1.0
    complexity = genome.mechanism.complexity() / complexity_reference
    falsification_term = 0.0 if falsification.passed else 1.0
    total = (
        0.30 * prediction_error
        + 0.15 * complexity
        + 0.25 * falsification_term
        + 0.15 * (1.0 - depth)
        + 0.10 * (1.0 - coverage)
        + 0.05 * (1.0 - novelty)
    )
    return EvolutionEvaluation(
        genome_id=genome.genome_id,
        terms=EvolutionTerms(
            prediction=prediction_error,
            complexity=complexity,
            falsification=falsification_term,
            explanatory_depth=depth,
            validity_coverage=coverage,
            novelty=novelty,
            total=float(total),
        ),
        passed_falsification=falsification.passed,
        notes=notes,
    )


def _failure(
    genome: MechanismGenome,
    data: Mapping[str, np.ndarray],
    output: str,
    columns: Sequence[str],
    test_idx: np.ndarray,
    reason: str,
    complexity_reference: float,
    archive: "EvolutionArchive | None",
) -> EvolutionEvaluation:
    coverage, _ = _validity_coverage(genome.mechanism, data, test_idx)
    depth = structural_explanatory_depth(genome.mechanism)
    novelty = archive.novelty(genome) if archive is not None else 1.0
    complexity = genome.mechanism.complexity() / complexity_reference
    total = (
        0.30 * 1.0
        + 0.15 * complexity
        + 0.25 * 1.0
        + 0.15 * (1.0 - depth)
        + 0.10 * (1.0 - coverage)
        + 0.05 * (1.0 - novelty)
    )
    return EvolutionEvaluation(
        genome_id=genome.genome_id,
        terms=EvolutionTerms(
            prediction=1.0,
            complexity=complexity,
            falsification=1.0,
            explanatory_depth=depth,
            validity_coverage=coverage,
            novelty=novelty,
            total=float(total),
        ),
        passed_falsification=False,
        notes=[reason],
    )
