"""The NIA* model-selection objective.

NIA does not optimise compression or prediction alone.  The objective trades
model complexity against prediction, causal, transfer, interventional,
consistency, uncertainty-calibration and exploration errors.  Every term is
computed from a concrete evaluation; nothing is filled in by default.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..causal.graph import CausalGraph
from ..causal.scm import LinearGaussianSCM
from ..consistency.checker import ConsistencyReport
from ..core.mechanism import Mechanism
from ..metacognition.calibration import CalibrationReport
from ..metacognition.understanding_assessment import (
    explanatory_depth_from_sources,
)


@dataclass
class ObjectiveWeights:
    """Weights for the NIA* objective.

    Understanding terms outweigh pure prediction.  ``prediction`` is further
    discounted by ``prediction_understanding_discount`` times the mechanism's
    explanatory depth, so a prediction-only model cannot win on fit alone.
    """

    complexity: float = 1.0
    prediction: float = 0.4
    causal: float = 1.8
    transfer: float = 1.5
    intervention: float = 1.8
    inconsistency: float = 1.8
    uncertainty: float = 1.0
    exploration: float = 1.0
    explanatory_depth: float = 1.5
    prediction_understanding_discount: float = 0.6

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value < 0:
                raise ValueError(f"weight {name!r} must be non-negative")
        if not 0.0 <= self.prediction_understanding_discount <= 1.0:
            raise ValueError(
                "prediction_understanding_discount must lie in [0, 1]")


@dataclass
class ObjectiveTerms:
    complexity: float
    prediction: float
    causal: float
    transfer: float
    intervention: float
    inconsistency: float
    uncertainty: float
    exploration: float
    explanatory_depth: float

    def as_dict(self) -> dict[str, float]:
        return vars(self)


@dataclass
class ObjectiveResult:
    total: float
    terms: ObjectiveTerms
    contributions: dict[str, float]
    weights: ObjectiveWeights

    def to_dict(self) -> dict[str, Any]:
        return {"total": self.total, "terms": self.terms.as_dict(),
                "contributions": self.contributions,
                "weights": vars(self.weights)}


def normalized_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    scale = float(np.std(y_true))
    return rmse / (scale + 1e-12)


def structural_hamming_distance(a: CausalGraph, b: CausalGraph) -> float:
    """Edge symmetric difference normalised by the union of edges."""
    union = a.edges | b.edges
    if not union:
        return 0.0
    return len(a.edges ^ b.edges) / len(union)


def intervention_prediction_error(
    true_scm: LinearGaussianSCM, candidate_scm: LinearGaussianSCM,
    interventions: dict[str, float], query_vars: list[str],
) -> float:
    """Normalised error of predicted interventional means."""
    true_dist = true_scm.interventional_distribution(interventions)
    cand_dist = candidate_scm.interventional_distribution(interventions)
    true_idx = {n: i for i, n in enumerate(true_scm.graph.nodes)}
    cand_idx = {n: i for i, n in enumerate(candidate_scm.graph.nodes)}
    obs_sd = np.sqrt(np.clip(np.diag(true_scm.observational_distribution().covariance()), 1e-12, None))
    errors = []
    for v in query_vars:
        diff = abs(float(true_dist.mean()[true_idx[v]]) - float(cand_dist.mean()[cand_idx[v]]))
        errors.append(diff / float(obs_sd[true_idx[v]]))
    return float(np.mean(errors))


def counterfactual_prediction_error(
    true_scm: LinearGaussianSCM, candidate_scm: LinearGaussianSCM,
    evidence: dict[str, float], interventions: dict[str, float], query_vars: list[str],
) -> float:
    true_cf = true_scm.counterfactual_distribution(evidence, interventions).mean()
    cand_cf = candidate_scm.counterfactual_distribution(evidence, interventions).mean()
    true_idx = {n: i for i, n in enumerate(true_scm.graph.nodes)}
    cand_idx = {n: i for i, n in enumerate(candidate_scm.graph.nodes)}
    obs_sd = np.sqrt(np.clip(np.diag(true_scm.observational_distribution().covariance()), 1e-12, None))
    return float(np.mean([abs(float(true_cf[true_idx[v]]) - float(cand_cf[cand_idx[v]]))
                          / float(obs_sd[true_idx[v]]) for v in query_vars]))


class NIAObjective:
    def __init__(self, weights: ObjectiveWeights | None = None):
        self.weights = weights or ObjectiveWeights()

    def score(self, terms: ObjectiveTerms) -> ObjectiveResult:
        w = self.weights
        depth = float(terms.explanatory_depth)
        if not 0.0 <= depth <= 1.0:
            raise ValueError("explanatory_depth must lie in [0, 1]")
        prediction_weight = w.prediction * (
            1.0 - w.prediction_understanding_discount * depth)
        contributions = {
            "complexity": w.complexity * terms.complexity,
            "prediction": prediction_weight * terms.prediction,
            "causal": w.causal * terms.causal,
            "transfer": w.transfer * terms.transfer,
            "intervention": w.intervention * terms.intervention,
            "inconsistency": w.inconsistency * terms.inconsistency,
            "uncertainty": w.uncertainty * terms.uncertainty,
            "exploration": w.exploration * terms.exploration,
            "explanatory_depth": w.explanatory_depth * (1.0 - depth),
        }
        return ObjectiveResult(float(sum(contributions.values())), terms, contributions, w)

    def select_best(self, scored: list[tuple[object, ObjectiveResult]]) -> tuple[object, ObjectiveResult]:
        if not scored:
            raise ValueError("no candidates to select from")
        return min(scored, key=lambda t: t[1].total)


def predict_rows(mechanism: Mechanism, data: dict[str, np.ndarray], output: str) -> np.ndarray:
    """Evaluate a mechanism row-by-row on a tabular dataset."""
    n = len(data[output])
    preds = np.empty(n)
    for i in range(n):
        inputs = {k: float(v[i]) for k, v in data.items() if k != output}
        result = mechanism.predict(inputs)
        if output not in result.values:
            raise KeyError(f"mechanism {mechanism.id!r} does not produce {output!r}")
        preds[i] = result.values[output]
    return preds


def evaluate_model(
    mechanism: Mechanism,
    *,
    holdout: dict[str, np.ndarray],
    output: str,
    true_graph: CausalGraph,
    estimated_graph: CausalGraph,
    transfer_data: dict[str, np.ndarray],
    transfer_output: str,
    true_scm: LinearGaussianSCM,
    candidate_scm: LinearGaussianSCM,
    interventions: dict[str, float],
    query_vars: list[str],
    consistency: ConsistencyReport,
    calibration: CalibrationReport,
    exploration_error: float,
    support_sources: set[str],
    complexity_reference: float = 50.0,
    weights: ObjectiveWeights | None = None,
) -> ObjectiveResult:
    """Compute all objective terms from concrete evaluations.

    ``support_sources`` names the evidence sources that actually support the
    mechanism; it is required because explanatory depth is measured, not
    assumed.
    """
    if complexity_reference <= 0:
        raise ValueError("complexity_reference must be positive")
    if exploration_error < 0:
        raise ValueError("exploration_error must be non-negative")
    terms = ObjectiveTerms(
        complexity=mechanism.complexity() / complexity_reference,
        prediction=normalized_rmse(holdout[output], predict_rows(mechanism, holdout, output)),
        causal=structural_hamming_distance(true_graph, estimated_graph),
        transfer=normalized_rmse(transfer_data[transfer_output],
                                 predict_rows(mechanism, transfer_data, transfer_output)),
        intervention=intervention_prediction_error(true_scm, candidate_scm, interventions, query_vars),
        inconsistency=consistency.penalty(),
        uncertainty=calibration.ece,
        exploration=float(exploration_error),
        explanatory_depth=explanatory_depth_from_sources(
            mechanism, support_sources),
    )
    return NIAObjective(weights).score(terms)


def mechanism_intervention_error(
    true_mechanism: Mechanism,
    candidate_mechanism: Mechanism,
    domain: Any,
    interventions: dict[str, float],
    query_vars: list[str] | None = None,
    n_samples: int = 500,
    rng: np.random.Generator | None = None,
) -> float:
    """Compare interventional means of two functional mechanisms.

    Non-intervened inputs are sampled from the domain's validity box; the
    intervened variables are clamped.  This is a genuine do-operation on a
    functional law, not a conditional prediction.
    """
    rng = rng or np.random.default_rng(0)
    query_vars = query_vars or [domain.output]
    free = [k for k in domain.inputs if k not in interventions]
    samples = {k: rng.uniform(float(domain.bounds[k][0]),
                              float(domain.bounds[k][1]), size=n_samples) for k in free}
    true_vals = {q: np.empty(n_samples) for q in query_vars}
    cand_vals = {q: np.empty(n_samples) for q in query_vars}
    for i in range(n_samples):
        point = {k: float(samples[k][i]) for k in free}
        point.update({k: float(v) for k, v in interventions.items()})
        rt = true_mechanism.predict(point)
        rc = candidate_mechanism.predict(point)
        for q in query_vars:
            if q not in rt.values or q not in rc.values:
                raise KeyError(f"both mechanisms must produce {q!r}")
            true_vals[q][i] = rt.values[q]
            cand_vals[q][i] = rc.values[q]
    errors = []
    for q in query_vars:
        scale = float(np.std(true_vals[q]))
        if scale <= 1e-12:
            # A deterministic interventional outcome has no spread to
            # normalise by; use its magnitude (with a unit floor) instead of
            # dividing by an artificial epsilon and exploding the objective.
            scale = max(abs(float(np.mean(true_vals[q]))), 1.0)
        errors.append(abs(float(np.mean(true_vals[q])) - float(np.mean(cand_vals[q]))) / scale)
    return float(np.mean(errors))
