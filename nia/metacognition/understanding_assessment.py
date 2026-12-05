"""Separate predictive success from actual mechanistic understanding.

A mechanism that predicts held-out rows is not automatically understood.  This
assessment counts explicit support: causal edges backed by intervention or
simulation, interventional evidence, transfer evidence, compression, and
falsification outcomes.  Prediction-only mechanisms are reported as such.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.evidence import evidence_source_categories
from ..core.network import MechanismNetwork
from ..memory.store import MemoryStore


SUPPORT_SOURCES = frozenset({
    "intervention", "simulation", "transfer", "crosscheck",
    "deeper_explanation", "cross_domain_unification", "principle",
})
COMPRESSION_MARKER = "[compressed]"


@dataclass(frozen=True)
class SupportSignals:
    causal: bool
    interventional: bool
    transfer: bool
    compression: bool
    derivation: bool
    prediction_only: bool

    def to_dict(self) -> dict[str, bool]:
        return {
            "causal": self.causal,
            "interventional": self.interventional,
            "transfer": self.transfer,
            "compression": self.compression,
            "derivation": self.derivation,
            "prediction_only": self.prediction_only,
        }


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


def evidence_sources(mechanism: Any, memory: MemoryStore) -> set[str]:
    sources: set[str] = set()
    for evidence_id in mechanism.evidence_ids:
        try:
            evidence = memory.get_evidence(evidence_id)
        except KeyError:
            continue
        sources.add(evidence.source)
        source = evidence.context.get("source")
        if isinstance(source, str):
            sources.add(source)
        aggregated = evidence.context.get("sources")
        if isinstance(aggregated, (list, tuple, set, frozenset)):
            sources.update(str(item) for item in aggregated)
    return sources


def support_signals_from_sources(
    mechanism: Any,
    sources: set[str],
    compressed: bool | None = None,
) -> SupportSignals:
    categories: set[str] = set()
    for source in sources:
        categories |= evidence_source_categories(source)
    interventional = "intervention" in categories
    simulation = "simulation" in categories
    transfer = "transfer" in categories
    causal = bool(mechanism.causal_edges) and (
        interventional or simulation or "deeper_explanation" in categories)
    if compressed is None:
        compressed = COMPRESSION_MARKER in mechanism.description
    derivation = bool(mechanism.derived_from)
    supported = any(prediction.status == "supported"
                    for prediction in mechanism.predictions)
    prediction_only = supported and not (
        causal or interventional or transfer or compressed or derivation)
    return SupportSignals(
        causal=causal,
        interventional=interventional,
        transfer=transfer,
        compression=compressed,
        derivation=derivation,
        prediction_only=prediction_only,
    )


def support_signals(mechanism: Any, memory: MemoryStore) -> SupportSignals:
    return support_signals_from_sources(
        mechanism, evidence_sources(mechanism, memory))


def explanatory_depth_from_sources(
    mechanism: Any,
    sources: set[str],
    compressed: bool | None = None,
) -> float:
    """Weighted count of independent explanatory signals, in [0, 1]."""
    signals = support_signals_from_sources(mechanism, sources, compressed)
    return (0.30 * signals.causal
            + 0.25 * signals.interventional
            + 0.20 * signals.transfer
            + 0.15 * signals.derivation
            + 0.10 * signals.compression)


def explanatory_depth(mechanism: Any, memory: MemoryStore) -> float:
    return explanatory_depth_from_sources(
        mechanism, evidence_sources(mechanism, memory))


def assess(network: MechanismNetwork,
           memory: MemoryStore) -> UnderstandingAssessment:
    mechanisms = list(network.all())
    causal = interventional = transfer = compressed = prediction_only = 0
    supported_total = tested_total = 0
    depth_total = 0.0
    no_evidence = no_causal = no_intervention = no_predictions = 0
    for mechanism in mechanisms:
        sources = evidence_sources(mechanism, memory)
        signals = support_signals_from_sources(mechanism, sources)
        depth_total += explanatory_depth_from_sources(mechanism, sources)
        supported = sum(1 for prediction in mechanism.predictions
                        if prediction.status == "supported")
        tested = sum(1 for prediction in mechanism.predictions
                     if prediction.status in {"supported", "refuted"})
        supported_total += supported
        tested_total += tested
        if signals.causal:
            causal += 1
        if signals.interventional:
            interventional += 1
        if signals.transfer:
            transfer += 1
        if signals.compression:
            compressed += 1
        if signals.prediction_only:
            prediction_only += 1
        if not mechanism.evidence_ids:
            no_evidence += 1
        if not signals.causal:
            no_causal += 1
        if not signals.interventional:
            no_intervention += 1
        if not mechanism.predictions:
            no_predictions += 1

    count = max(len(mechanisms), 1)
    pass_rate = supported_total / tested_total if tested_total else 0.0
    score = 0.90 * depth_total / count + 0.10 * pass_rate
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
