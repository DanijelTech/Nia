"""Separate predictive success from actual mechanistic understanding.

A mechanism that predicts held-out rows is not automatically understood.  This
assessment counts explicit support: causal edges backed by intervention or
simulation, interventional evidence, transfer evidence, compression, and
falsification outcomes.  Prediction-only mechanisms are reported as such.
"""
from __future__ import annotations

from dataclasses import dataclass, field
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
    support_score: float
    gaps: list[str]
    understanding_rate: float = 0.0
    mechanisms_understood: int = 0
    mechanisms_not_understood: int = 0
    mechanisms_refuted: int = 0
    per_mechanism: list[dict[str, Any]] = field(default_factory=list)

    @property
    def understanding_score(self) -> float:
        """Deprecated alias for ``support_score``; not the understanding gate."""
        return self.support_score

    def to_dict(self) -> dict[str, Any]:
        return {
            "mechanisms": self.mechanisms,
            "with_causal_support": self.with_causal_support,
            "with_interventional_support": self.with_interventional_support,
            "with_transfer_support": self.with_transfer_support,
            "with_compression_support": self.with_compression_support,
            "prediction_only": self.prediction_only,
            "falsification_pass_rate": self.falsification_pass_rate,
            "support_score": self.support_score,
            "understanding_score": self.support_score,
            "understanding_rate": self.understanding_rate,
            "mechanisms_understood": self.mechanisms_understood,
            "mechanisms_not_understood": self.mechanisms_not_understood,
            "mechanisms_refuted": self.mechanisms_refuted,
            "per_mechanism": list(self.per_mechanism),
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


UNDERSTANDING_STEPS = (
    "hypothesis", "mechanism", "explanation", "novel_prediction",
    "independent_test", "alternatives", "reasoning_audit",
    "epistemic_status",
)


@dataclass(frozen=True)
class UnderstandingStep:
    name: str
    satisfied: bool
    reason: str
    evidence_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "satisfied": self.satisfied,
            "reason": self.reason,
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass(frozen=True)
class MechanismUnderstanding:
    mechanism_id: str
    status: str  # "understood" | "not_understood" | "refuted"
    steps: tuple[UnderstandingStep, ...]
    missing: tuple[str, ...]
    support_sources: tuple[str, ...]
    support_score: float

    @property
    def understood(self) -> bool:
        return self.status == "understood"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mechanism_id": self.mechanism_id,
            "status": self.status,
            "understood": self.understood,
            "missing": list(self.missing),
            "support_sources": list(self.support_sources),
            "support_score": self.support_score,
            "steps": [step.to_dict() for step in self.steps],
        }


class UnderstandingGate:
    """The mandatory eight-step gate for calling a mechanism understood.

    Prediction, calibration and a good fit are necessary but never sufficient.
    A mechanism is ``understood`` only when all eight steps are independently
    evidenced.  Otherwise it stays ``not_understood`` (the honest "I do not
    understand" state) or ``refuted``.
    """

    STEPS = UNDERSTANDING_STEPS

    def __init__(self, memory: MemoryStore) -> None:
        self.memory = memory

    def _records(self, mechanism: Any) -> list[Any]:
        records: list[Any] = []
        for evidence_id in mechanism.evidence_ids:
            try:
                records.append(self.memory.get_evidence(evidence_id))
            except KeyError:
                continue
        return records

    def assess(self, mechanism: Any) -> MechanismUnderstanding:
        records = self._records(mechanism)
        sources = evidence_sources(mechanism, self.memory)
        categories: set[str] = set()
        for source in sources:
            categories |= evidence_source_categories(source)
        contexts = [dict(record.context) for record in records]

        alternatives = any(
            context.get("source") == "hypothesis_search"
            or (isinstance(context.get("alternatives"), (list, tuple))
                and len(context["alternatives"]) >= 2)
            or context.get("discriminated") is True
            for context in contexts)
        structural = (
            not mechanism.validate()
            and bool(mechanism.laws)
            and bool(mechanism.validity_conditions)
            and bool(mechanism.causal_edges
                     or mechanism.qualitative_relations
                     or mechanism.derived_from))
        supported = [prediction for prediction in mechanism.predictions
                     if prediction.status == "supported"]
        depth = explanatory_depth_from_sources(mechanism, sources)
        explanation = bool(supported) and depth > 0.0
        novel = any(
            prediction.status == "supported"
            and bool(prediction.supporting_evidence)
            for prediction in mechanism.predictions)
        independent = bool(
            categories & {"intervention", "transfer", "crosscheck"}) or any(
                source.startswith(("independent:", "measurement:"))
                for source in sources)
        audit = any(
            context.get("source") in {"reasoning_trace", "research_steps"}
            and bool(context.get("steps"))
            for context in contexts)
        refuted = bool(
            mechanism.counter_evidence
            or mechanism.status == "invalidated"
            or any(prediction.status == "refuted"
                   for prediction in mechanism.predictions))

        support_complete = all((
            alternatives, structural, explanation, novel, independent,
            alternatives, audit))
        steps = (
            UnderstandingStep(
                "hypothesis", alternatives,
                "competing hypotheses or alternatives are recorded"
                if alternatives else
                "no recorded hypothesis search with competing alternatives"),
            UnderstandingStep(
                "mechanism", structural,
                "explicit, valid mechanism with structure and validity"
                if structural else
                "mechanism is malformed, lacks validity conditions or has no "
                "causal/qualitative/derived structure"),
            UnderstandingStep(
                "explanation", explanation,
                "at least one supported prediction and non-zero explanatory "
                "depth" if explanation else
                "no supported prediction with explanatory support"),
            UnderstandingStep(
                "novel_prediction", novel,
                "a supported prediction was made before its independent test"
                if novel else
                "no supported prediction has independent test evidence"),
            UnderstandingStep(
                "independent_test", independent,
                "interventional, transfer or cross-source evidence exists"
                if independent else
                "no independent or interventional test evidence"),
            UnderstandingStep(
                "alternatives", alternatives,
                "alternative explanations were recorded or discriminated"
                if alternatives else
                "alternative explanations were not recorded"),
            UnderstandingStep(
                "reasoning_audit", audit,
                "reasoning steps and assumptions are recorded"
                if audit else
                "no reasoning-trace evidence with explicit steps"),
            UnderstandingStep(
                "epistemic_status", not refuted and support_complete,
                "all support steps hold and no refutation is recorded"
                if not refuted else
                "mechanism is refuted or has counter-evidence"),
        )
        if refuted:
            status = "refuted"
        elif all(step.satisfied for step in steps):
            status = "understood"
        else:
            status = "not_understood"
        return MechanismUnderstanding(
            mechanism_id=mechanism.id,
            status=status,
            steps=steps,
            missing=tuple(step.name for step in steps if not step.satisfied),
            support_sources=tuple(sorted(sources)),
            support_score=float(depth),
        )


def assess(network: MechanismNetwork,
           memory: MemoryStore) -> UnderstandingAssessment:
    mechanisms = list(network.all())
    causal = interventional = transfer = compressed = prediction_only = 0
    supported_total = tested_total = 0
    depth_total = 0.0
    no_evidence = no_causal = no_intervention = no_predictions = 0
    gate = UnderstandingGate(memory)
    per_mechanism: list[dict[str, Any]] = []
    understood = not_understood = refuted_mechanisms = 0
    for mechanism in mechanisms:
        assessment = gate.assess(mechanism)
        per_mechanism.append(assessment.to_dict())
        if assessment.status == "understood":
            understood += 1
        elif assessment.status == "refuted":
            refuted_mechanisms += 1
        else:
            not_understood += 1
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
    if not_understood:
        gaps.append(
            f"{not_understood} mechanism(s) are not understood; the eight-step "
            "gate is not satisfied")
    if refuted_mechanisms:
        gaps.append(f"{refuted_mechanisms} mechanism(s) are refuted")
    return UnderstandingAssessment(
        mechanisms=len(mechanisms),
        with_causal_support=causal,
        with_interventional_support=interventional,
        with_transfer_support=transfer,
        with_compression_support=compressed,
        prediction_only=prediction_only,
        falsification_pass_rate=pass_rate,
        support_score=float(score),
        gaps=gaps,
        understanding_rate=(understood / count if mechanisms else 0.0),
        mechanisms_understood=understood,
        mechanisms_not_understood=not_understood,
        mechanisms_refuted=refuted_mechanisms,
        per_mechanism=per_mechanism,
    )
