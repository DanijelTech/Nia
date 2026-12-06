"""Read-only snapshot of how much understanding the network currently holds.

The snapshot is deliberately simple and auditable: mechanism counts, evidence
count, prediction outcomes and mean parameter uncertainty.  It is not a
progress score and it is not a substitute for falsification; it is the
observable surface that lets an operator see whether the network is growing,
stalling or accumulating unresolved uncertainty.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.mechanism import Mechanism
from ..core.network import MechanismNetwork
from ..memory.store import MemoryStore
from .understanding_assessment import UnderstandingGate


@dataclass
class UnderstandingSnapshot:
    mechanisms: int
    active_mechanisms: int
    invalidated_mechanisms: int
    evidence_items: int
    predictions: int
    supported_predictions: int
    refuted_predictions: int
    untested_predictions: int
    inconclusive_predictions: int
    mean_parameter_relative_uncertainty: float | None
    mechanisms_understood: int = 0
    mechanisms_not_understood: int = 0
    mechanisms_refuted: int = 0
    domains: dict[str, int] = field(default_factory=dict)
    mechanism_details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mechanisms": self.mechanisms,
            "active_mechanisms": self.active_mechanisms,
            "invalidated_mechanisms": self.invalidated_mechanisms,
            "evidence_items": self.evidence_items,
            "predictions": self.predictions,
            "supported_predictions": self.supported_predictions,
            "refuted_predictions": self.refuted_predictions,
            "untested_predictions": self.untested_predictions,
            "inconclusive_predictions": self.inconclusive_predictions,
            "mean_parameter_relative_uncertainty":
                self.mean_parameter_relative_uncertainty,
            "mechanisms_understood": self.mechanisms_understood,
            "mechanisms_not_understood": self.mechanisms_not_understood,
            "mechanisms_refuted": self.mechanisms_refuted,
            "domains": dict(self.domains),
            "mechanism_details": list(self.mechanism_details),
        }


def _parameter_summary(distribution: Any) -> dict[str, float]:
    return {
        "mean": float(np.asarray(distribution.mean()).reshape(-1)[0]),
        "std": float(np.asarray(distribution.std()).reshape(-1)[0]),
    }


def _mechanism_summary(mechanism: Mechanism,
                       understanding: dict[str, Any] | None = None
                       ) -> dict[str, Any]:
    laws = []
    for law in mechanism.laws:
        laws.append({
            "name": law.name,
            "form": law.form,
            "description": law.description,
            "inputs": list(law.inputs),
            "outputs": list(law.outputs),
            "expressions": {name: str(expr)
                            for name, expr in law.expressions.items()},
            "parameters": {name: _parameter_summary(distribution)
                           for name, distribution in law.params.items()},
        })
    return {
        "id": mechanism.id,
        "name": mechanism.name,
        "domain": mechanism.domain,
        "status": mechanism.status,
        "description": mechanism.description,
        "laws": laws,
        "validity_conditions": [condition.description
                                for condition in mechanism.validity_conditions],
        "evidence_ids": list(mechanism.evidence_ids),
        "predictions": [{"statement": prediction.statement,
                         "status": prediction.status}
                        for prediction in mechanism.predictions],
        "understanding": dict(understanding or {}),
        "limitations": list(mechanism.limitations),
    }


def _mechanisms_from_memory(memory: MemoryStore) -> list[Mechanism]:
    found: list[Mechanism] = []
    for tier in (1, 2, 3):
        for item in memory.items_in_tier(tier):
            if item.kind == "mechanism":
                found.append(Mechanism.from_dict(item.payload))
    return found


def _evidence_count(memory: MemoryStore) -> int:
    total = 0
    for tier in (1, 2, 3, 4):
        total += sum(1 for item in memory.items_in_tier(tier)
                     if item.kind == "evidence")
    return total


def understanding_snapshot(network: MechanismNetwork | None,
                           memory: MemoryStore) -> UnderstandingSnapshot:
    """Count mechanisms, evidence, predictions and parameter uncertainty."""
    mechanisms = (list(network.all()) if network is not None
                  else _mechanisms_from_memory(memory))
    active = sum(1 for mechanism in mechanisms
                 if mechanism.status == "active")
    invalidated = sum(1 for mechanism in mechanisms
                      if mechanism.status == "invalidated")
    predictions = [prediction for mechanism in mechanisms
                   for prediction in mechanism.predictions]
    supported = sum(1 for prediction in predictions
                    if prediction.status == "supported")
    refuted = sum(1 for prediction in predictions
                  if prediction.status == "refuted")
    untested = sum(1 for prediction in predictions
                   if prediction.status == "untested")
    inconclusive = sum(1 for prediction in predictions
                       if prediction.status == "inconclusive")
    uncertainties: list[float] = []
    for mechanism in mechanisms:
        for law in mechanism.laws:
            for distribution in law.params.values():
                mean = float(np.asarray(distribution.mean()).reshape(-1)[0])
                std = float(np.asarray(distribution.std()).reshape(-1)[0])
                if abs(mean) > 1e-12:
                    uncertainties.append(std / abs(mean))
    domains: dict[str, int] = {}
    for mechanism in mechanisms:
        domains[mechanism.domain] = domains.get(mechanism.domain, 0) + 1
    gate = UnderstandingGate(memory)
    assessments = [gate.assess(mechanism) for mechanism in mechanisms]
    understood = sum(1 for assessment in assessments
                     if assessment.status == "understood")
    not_understood = sum(1 for assessment in assessments
                         if assessment.status == "not_understood")
    refuted_mechanisms = sum(1 for assessment in assessments
                             if assessment.status == "refuted")
    return UnderstandingSnapshot(
        mechanisms=len(mechanisms),
        active_mechanisms=active,
        invalidated_mechanisms=invalidated,
        evidence_items=_evidence_count(memory),
        predictions=len(predictions),
        supported_predictions=supported,
        refuted_predictions=refuted,
        untested_predictions=untested,
        inconclusive_predictions=inconclusive,
        mean_parameter_relative_uncertainty=(
            float(np.mean(uncertainties)) if uncertainties else None),
        mechanisms_understood=understood,
        mechanisms_not_understood=not_understood,
        mechanisms_refuted=refuted_mechanisms,
        domains=domains,
        mechanism_details=[
            _mechanism_summary(mechanism, assessment.to_dict())
            for mechanism, assessment in zip(mechanisms, assessments)
        ],
    )
