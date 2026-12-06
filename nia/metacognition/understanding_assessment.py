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
    evidenced.  The gate is deliberately adversarial: it rejects circular
    confirmation, apparent interventions, merely formal alternatives, empty
    reasoning traces and transfer that reuses the same underlying source.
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

    @staticmethod
    def _fingerprints(record: Any) -> set[str]:
        context = dict(record.context)
        values: set[str] = set()
        for key in ("sha256", "source_url", "dataset", "table"):
            value = context.get(key)
            if value:
                values.add(f"{key}:{value}")
        return values

    @classmethod
    def _induction_fingerprints(cls, records: list[Any]) -> set[str]:
        fingerprints: set[str] = set()
        for record in records:
            context = dict(record.context)
            role = context.get("role")
            induction = (
                context.get("environment") == "train"
                or role in {"training", "induction"}
                or (context.get("source_url") is not None
                    and role not in {"test", "verification", "intervention",
                                     "independent"}))
            if induction:
                fingerprints |= cls._fingerprints(record)
        return fingerprints

    @staticmethod
    def _valid_intervention(record: Any) -> bool:
        context = dict(record.context)
        intervention = context.get("intervention")
        if not isinstance(intervention, dict) or not intervention:
            return False
        design = context.get("design")
        controlled = context.get("controlled")
        if design not in {"do", "randomized", "interventional"} and controlled is not True:
            return False
        return any(key in context for key in
                   ("outcome", "observed", "effect", "error"))

    @classmethod
    def _independent_record(cls, record: Any,
                            induction: set[str]) -> bool:
        context = dict(record.context)
        if context.get("simulated") is True:
            return False
        if cls._fingerprints(record) & induction:
            return False
        if context.get("independent_source") is True:
            return True
        if context.get("external") is True:
            return True
        if record.source.startswith(("independent:", "external:",
                                     "measurement:")):
            return True
        if context.get("source") in {"independent_measurement",
                                     "external_measurement"}:
            return True
        if ("crosscheck" in evidence_source_categories(record.source)
                and isinstance(context.get("sources"),
                               (list, tuple, set, frozenset))
                and len(set(context["sources"])) >= 2):
            return True
        return bool(cls._valid_intervention(record)
                    and context.get("external") is True)

    @classmethod
    def _prediction_tested(cls, prediction: Any, records: dict[str, Any],
                           induction: set[str]) -> bool:
        if prediction.status != "supported":
            return False
        for evidence_id in prediction.supporting_evidence:
            record = records.get(evidence_id)
            if record is None:
                continue
            context = dict(record.context)
            if context.get("environment") == "train":
                continue
            if context.get("role") == "training":
                continue
            if cls._fingerprints(record) & induction:
                continue
            if (context.get("role") in {"test", "verification"}
                    or context.get("environment") == "verify"
                    or context.get("design") in {"do", "randomized"}
                    or context.get("independent_source") is True
                    or cls._valid_intervention(record)):
                return True
        return False

    @staticmethod
    def _alternatives_compared(records: list[Any]) -> bool:
        for record in records:
            context = dict(record.context)
            alternatives = context.get("alternatives")
            if (not isinstance(alternatives, (list, tuple))
                    or len(alternatives) < 2):
                continue
            comparison = (context.get("posterior") or context.get("bic")
                          or context.get("scores"))
            if (not isinstance(comparison, (list, tuple, dict))
                    or len(comparison) < 2):
                continue
            if context.get("selected") or context.get("winner") or context.get("rejected"):
                return True
            if (context.get("discriminated") is True
                    and context.get("winner")
                    and context.get("losers")):
                return True
        return False

    @staticmethod
    def _reasoning_audit(records: list[Any]) -> bool:
        for record in records:
            context = dict(record.context)
            if context.get("source") not in {"reasoning_trace",
                                             "research_steps"}:
                continue
            steps = context.get("steps")
            if (not isinstance(steps, (list, tuple)) or len(steps) < 3):
                continue
            if not all(
                    isinstance(step, dict)
                    and (step.get("name") or step.get("step"))
                    and (step.get("summary") or step.get("detail"))
                    for step in steps):
                continue
            if not context.get("assumptions"):
                continue
            if not (context.get("conclusion") or context.get("decision")):
                continue
            if not context.get("failure_conditions"):
                continue
            if not (context.get("evidence_ids") or context.get("supports")):
                continue
            return True
        return False

    def assess(self, mechanism: Any) -> MechanismUnderstanding:
        records = self._records(mechanism)
        record_map = {record.id: record for record in records}
        induction = self._induction_fingerprints(records)
        sources = evidence_sources(mechanism, self.memory)

        alternatives = self._alternatives_compared(records)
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
            self._prediction_tested(prediction, record_map, induction)
            for prediction in supported)
        independent = any(
            self._independent_record(record, induction)
            for record in records)
        audit = self._reasoning_audit(records)
        refuted = bool(
            mechanism.counter_evidence
            or mechanism.status == "invalidated"
            or any(prediction.status == "refuted"
                   for prediction in mechanism.predictions))

        support_complete = all((
            alternatives, structural, explanation, novel, independent,
            audit))
        steps = (
            UnderstandingStep(
                "hypothesis", alternatives,
                "competing hypotheses were compared and one was selected"
                if alternatives else
                "no compared alternatives with scores and a selection"),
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
                "a supported prediction was tested on evidence that is not "
                "the training/induction record"
                if novel else
                "no supported prediction was tested on non-training evidence"),
            UnderstandingStep(
                "independent_test", independent,
                "external, independent or cross-source evidence exists"
                if independent else
                "no external/independent evidence; simulation or same-source "
                "transfer is not independence"),
            UnderstandingStep(
                "alternatives", alternatives,
                "alternative explanations were compared or discriminated"
                if alternatives else
                "alternative explanations were not compared or discriminated"),
            UnderstandingStep(
                "reasoning_audit", audit,
                "substantive reasoning trace with assumptions, steps, "
                "conclusion, failure conditions and evidence references"
                if audit else
                "reasoning trace is missing a conclusion, failure conditions, "
                "evidence references or at least three detailed steps"),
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
