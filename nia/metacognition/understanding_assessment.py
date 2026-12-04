"""Separate predictive success from actual mechanistic understanding.

A mechanism that predicts held-out rows is not automatically understood.  This
assessment counts explicit support: causal edges backed by intervention or
simulation, interventional evidence, transfer evidence, compression, and
falsification outcomes.  Prediction-only mechanisms are reported as such.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.network import MechanismNetwork
from ..memory.store import MemoryStore


@dataclass(frozen=True)
class UnderstandingAssessment:
    mechanisms: int
    with_causal_support: int
    with_interventional_support: int
    with_transfer_support: int
    with_compression_support: int
    prediction_only: int
    falsification_pass_rate: float
    understanding_score: float
    gaps: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mechanisms": self.mechanisms,
            "with_causal_support": self.with_causal_support,
            "with_interventional_support": self.with_interventional_support,
            "with_transfer_support": self.with_transfer_support,
            "with_compression_support": self.with_compression_support,
            "prediction_only": self.prediction_only,
            "falsification_pass_rate": self.falsification_pass_rate,
            "understanding_score": self.understanding_score,
            "gaps": list(self.gaps),
        }


def _evidence_sources(mechanism: Any, memory: MemoryStore) -> set[str]:
    sources: set[str] = set()
    for evidence_id in mechanism.evidence_ids:
        try:
            evidence = memory.get_evidence(evidence_id)
        except KeyError:
            continue
        source = evidence.context.get("source")
        if isinstance(source, str):
            sources.add(source)
    return sources


def assess(network: MechanismNetwork,
           memory: MemoryStore) -> UnderstandingAssessment:
    mechanisms = list(network.all())
    causal = interventional = transfer = compressed = prediction_only = 0
    supported_total = tested_total = 0
    no_evidence = no_causal = no_intervention = no_predictions = 0
    for mechanism in mechanisms:
        sources = _evidence_sources(mechanism, memory)
        has_intervention = "intervention" in sources
        has_transfer = "transfer" in sources or "crosscheck" in sources
        has_causal = bool(mechanism.causal_edges) and (
            has_intervention or "simulation" in sources)
        has_compression = "[compressed]" in mechanism.description
        supported = sum(1 for prediction in mechanism.predictions
                        if prediction.status == "supported")
        tested = sum(1 for prediction in mechanism.predictions
                     if prediction.status in {"supported", "refuted"})
        supported_total += supported
        tested_total += tested
        if has_causal:
            causal += 1
        if has_intervention:
            interventional += 1
        if has_transfer:
            transfer += 1
        if has_compression:
            compressed += 1
        if supported and not (has_causal or has_intervention
                              or has_transfer or has_compression):
            prediction_only += 1
        if not mechanism.evidence_ids:
            no_evidence += 1
        if not has_causal:
            no_causal += 1
        if not has_intervention:
            no_intervention += 1
        if not mechanism.predictions:
            no_predictions += 1

    count = max(len(mechanisms), 1)
    pass_rate = supported_total / tested_total if tested_total else 0.0
    score = (0.30 * causal / count
             + 0.25 * interventional / count
             + 0.20 * transfer / count
             + 0.15 * compressed / count
             + 0.10 * pass_rate)
    gaps: list[str] = []
    if no_evidence:
        gaps.append(f"{no_evidence} mechanism(s) have no recorded evidence")
    if no_causal:
        gaps.append(f"{no_causal} mechanism(s) have no causal/interventional support")
    if no_intervention:
        gaps.append(f"{no_intervention} mechanism(s) have no interventional evidence")
    if prediction_only:
        gaps.append(f"{prediction_only} mechanism(s) are prediction-only")
    if no_predictions:
        gaps.append(f"{no_predictions} mechanism(s) have no falsifiable predictions")
    return UnderstandingAssessment(
        mechanisms=len(mechanisms),
        with_causal_support=causal,
        with_interventional_support=interventional,
        with_transfer_support=transfer,
        with_compression_support=compressed,
        prediction_only=prediction_only,
        falsification_pass_rate=pass_rate,
        understanding_score=float(score),
        gaps=gaps,
    )
