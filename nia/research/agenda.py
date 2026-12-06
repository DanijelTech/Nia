"""Autonomous research agenda: choose the next question from the network.

The agenda is deterministic and rule-based.  It inspects mechanism status,
evidence, predictions, parameter uncertainty, cross-domain similarity,
metacognitive gaps and unresolved consistency conflicts, then ranks the next
research actions.  No language model or opaque heuristic is involved.

Questions that only improve prediction are discounted for mechanisms that are
prediction-only: a model that fits but has no causal, interventional, transfer,
derivation or compression support must first be deepened, not merely refitted.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..consistency.checker import ConsistencyReport
from ..core.network import MechanismNetwork
from ..memory.store import MemoryStore
from ..metacognition.self_model import SelfModel
from ..metacognition.understanding_assessment import (
    SupportSignals,
    evidence_sources,
    support_signals_from_sources,
)


@dataclass
class ResearchQuestion:
    kind: str
    target: str
    score: float
    rationale: str
    details: dict[str, Any] = field(default_factory=dict)

    VALID_KINDS = frozenset({
        "repair", "gather_evidence", "test_prediction",
        "derive_predictions", "reduce_uncertainty", "resolve_conflict",
        "investigate_shared_structure", "falsify_aggressively",
        "deepen_mechanism", "seek_deeper_principle",
        "cross_domain_unification", "metacognitive_gap",
        "quantify_mechanism", "discriminate_mechanisms",
        "change_representation", "compress_for_understanding",
        "cross_level_consistency", "evolve_mechanisms",
        "aggressively_falsify", "probe_validity_boundary",
        "resolve_level_conflict", "merge_mechanisms", "audit_reasoning",
    })

    def __post_init__(self) -> None:
        if self.kind not in self.VALID_KINDS:
            raise ValueError(f"unknown research question kind {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "target": self.target, "score": self.score,
                "rationale": self.rationale, "details": self.details}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "ResearchQuestion":
        return ResearchQuestion(kind=str(d["kind"]), target=str(d["target"]),
                                score=float(d["score"]),
                                rationale=str(d["rationale"]),
                                details=dict(d.get("details", {})))


class ResearchAgenda:
    def __init__(self, network: MechanismNetwork,
                 consistency: ConsistencyReport | None = None,
                 uncertainty_threshold: float = 0.2,
                 missing_link_threshold: float = 0.5,
                 memory: MemoryStore | None = None,
                 evidence_max_age_seconds: float | None = None,
                 self_model: SelfModel | None = None,
                 prediction_only_penalty: float = 0.6,
                 clock: Callable[[], float] = time.time) -> None:
        if evidence_max_age_seconds is not None:
            if evidence_max_age_seconds <= 0.0:
                raise ValueError("evidence_max_age_seconds must be positive")
            if memory is None:
                raise ValueError(
                    "evidence staleness needs a memory store")
        if not 0.0 < prediction_only_penalty <= 1.0:
            raise ValueError("prediction_only_penalty must lie in (0, 1]")
        self.network = network
        self.consistency = consistency or ConsistencyReport([], 0, 0)
        self.uncertainty_threshold = uncertainty_threshold
        self.missing_link_threshold = missing_link_threshold
        self.memory = memory
        self.evidence_max_age_seconds = evidence_max_age_seconds
        self.self_model = self_model
        self.prediction_only_penalty = prediction_only_penalty
        self.clock = clock

    def _support_signals(self) -> dict[str, SupportSignals]:
        signals: dict[str, SupportSignals] = {}
        for mechanism in self.network.all():
            sources = (evidence_sources(mechanism, self.memory)
                       if self.memory is not None else set())
            signals[mechanism.id] = support_signals_from_sources(
                mechanism, sources)
        return signals

    def questions(self) -> list[ResearchQuestion]:
        questions: list[ResearchQuestion] = []
        signals = self._support_signals()
        for mechanism in self.network.all():
            support = signals[mechanism.id]
            penalty = (self.prediction_only_penalty
                       if support.prediction_only else 1.0)
            suffix = ""
            if support.prediction_only:
                suffix = (" Prediction-only mechanism: causal, interventional, "
                          "transfer, derivation and compression support are all "
                          "absent, so prediction questions are discounted.")
            if mechanism.status == "invalidated":
                questions.append(ResearchQuestion(
                    "repair", mechanism.id, 1.0,
                    f"mechanism {mechanism.id!r} is invalidated and must be repaired",
                    {"invalidated_by": mechanism.invalidated_by}))
            if not mechanism.evidence_ids:
                questions.append(ResearchQuestion(
                    "gather_evidence", mechanism.id, 0.8 * penalty,
                    f"mechanism {mechanism.id!r} has no recorded evidence.{suffix}",
                    {"limitations": list(mechanism.limitations)}))
            elif (mechanism.predictions
                  and self.evidence_max_age_seconds is not None
                  and self.memory is not None):
                ages: list[float] = []
                for evidence_id in mechanism.evidence_ids:
                    try:
                        ages.append(
                            self.clock() - self.memory.get(evidence_id).created)
                    except KeyError:
                        continue
                if ages and max(ages) > self.evidence_max_age_seconds:
                    bucket = int(
                        self.clock() // self.evidence_max_age_seconds)
                    questions.append(ResearchQuestion(
                        "gather_evidence", mechanism.id, 0.7 * penalty,
                        f"evidence for {mechanism.id!r} is older than "
                        f"{self.evidence_max_age_seconds:g} seconds.{suffix}",
                        {"stale_bucket": bucket}))
            if mechanism.counter_evidence:
                questions.append(ResearchQuestion(
                    "repair", mechanism.id, 1.0,
                    f"mechanism {mechanism.id!r} has counter-evidence and "
                    "must be repaired or restricted",
                    {"counter_evidence": True}))
            refuted = [p.statement for p in mechanism.predictions if p.status == "refuted"]
            if refuted:
                questions.append(ResearchQuestion(
                    "repair", mechanism.id, 1.0,
                    f"mechanism {mechanism.id!r} has a refuted prediction and "
                    "must be repaired or restricted",
                    {"refuted_predictions": refuted}))
            untested = [p.statement for p in mechanism.predictions if p.status == "untested"]
            if untested:
                questions.append(ResearchQuestion(
                    "test_prediction", mechanism.id, 0.75 * penalty,
                    f"mechanism {mechanism.id!r} has untested predictions.{suffix}",
                    {"predictions": untested}))
            if not mechanism.predictions and mechanism.algebraic_outputs():
                questions.append(ResearchQuestion(
                    "derive_predictions", mechanism.id, 0.95 * penalty,
                    f"mechanism {mechanism.id!r} has no falsifiable predictions.{suffix}",
                    {"revision": mechanism.revision}))
            elif not mechanism.predictions and mechanism.qualitative_relations:
                questions.append(ResearchQuestion(
                    "quantify_mechanism", mechanism.id, 0.9,
                    f"qualitative mechanism {mechanism.id!r} has no quantitative "
                    "law; quantify it from fresh observations",
                    {"targets": sorted({relation.target
                                        for relation in mechanism.qualitative_relations}),
                     "sources": sorted({relation.source
                                        for relation in mechanism.qualitative_relations})}))
            if (mechanism.predictions
                    and not any("aggressive falsification" in limitation
                                for limitation in mechanism.limitations)):
                questions.append(ResearchQuestion(
                    "falsify_aggressively", mechanism.id, 0.72 * penalty,
                    f"mechanism {mechanism.id!r} has predictions but no "
                    f"aggressive falsification search.{suffix}",
                    {}))
            uncertainty = []
            for name, distribution in mechanism.parameter_distributions().items():
                mean = float(distribution.mean()[0])
                std = float(distribution.std()[0])
                if abs(mean) > 1e-12:
                    uncertainty.append((name, std / abs(mean)))
            if uncertainty:
                worst = max(uncertainty, key=lambda item: item[1])
                if worst[1] > self.uncertainty_threshold:
                    questions.append(ResearchQuestion(
                        "reduce_uncertainty", mechanism.id,
                        min(0.9, worst[1] / (2.0 * self.uncertainty_threshold))
                        * penalty,
                        f"parameter {worst[0]!r} of {mechanism.id!r} has relative "
                        f"uncertainty {worst[1]:.3g}.{suffix}",
                        {"parameter": worst[0], "relative_uncertainty": worst[1]}))

            if (mechanism.status == "active"
                    and mechanism.complexity() > 12
                    and "[compressed]" not in mechanism.description):
                questions.append(ResearchQuestion(
                    "compress_for_understanding", mechanism.id, 0.55,
                    f"mechanism {mechanism.id!r} has complexity "
                    f"{mechanism.complexity()} and has not been compressed; "
                    "try the explanatory scalpel",
                    {"complexity": mechanism.complexity()}))
            if (mechanism.status == "active"
                    and (mechanism.derived_from
                         or self.network.parts_of(mechanism.id))):
                questions.append(ResearchQuestion(
                    "cross_level_consistency", mechanism.id, 0.7,
                    f"mechanism {mechanism.id!r} has parents or parts; check "
                    "that the levels agree",
                    {"derived_from": list(mechanism.derived_from),
                     "parts": self.network.parts_of(mechanism.id)}))
            if (mechanism.status == "active" and mechanism.predictions
                    and mechanism.evidence_ids
                    and not any("evolution attempted" in limitation
                                for limitation in mechanism.limitations)):
                questions.append(ResearchQuestion(
                    "evolve_mechanisms", mechanism.id, 0.5,
                    f"mechanism {mechanism.id!r} has predictions and evidence; "
                    "try bounded evolutionary improvement",
                    {}))
            if (mechanism.status == "active"
                    and mechanism.algebraic_outputs()
                    and not any("validity boundary probed" in limitation
                                for limitation in mechanism.limitations)):
                bounds: dict[str, list[float]] = {}
                for condition in mechanism.validity_conditions:
                    if (condition.kind == "range"
                            and condition.low is not None
                            and condition.high is not None
                            and condition.variable in mechanism.external_inputs()):
                        bounds[condition.variable] = [
                            float(condition.low), float(condition.high)]
                if bounds:
                    variable = sorted(bounds)[0]
                    output = sorted(mechanism.algebraic_outputs())[0]
                    questions.append(ResearchQuestion(
                        "probe_validity_boundary", mechanism.id, 0.6,
                        f"mechanism {mechanism.id!r} declares a validity box; "
                        "probe the boundary instead of assuming it",
                        {"variable": variable, "output": output,
                         "bounds": bounds}))
            if (mechanism.status == "active"
                    and mechanism.evidence_ids
                    and not any("reasoning trace recorded" in limitation
                                for limitation in mechanism.limitations)):
                questions.append(ResearchQuestion(
                    "audit_reasoning", mechanism.id, 0.45,
                    f"mechanism {mechanism.id!r} has no reasoning audit; "
                    "record its assumptions, steps and failure conditions",
                    {"revision": mechanism.revision}))


            if mechanism.status == "active" and mechanism.predictions:
                deepen_score: float | None = None
                deepen_reason = ""
                if support.prediction_only:
                    deepen_score = 0.88
                    deepen_reason = (
                        f"mechanism {mechanism.id!r} predicts but is "
                        "prediction-only; deepen it before collecting more fits")
                elif mechanism.causal_edges and not support.causal:
                    deepen_score = 0.65
                    deepen_reason = (
                        f"mechanism {mechanism.id!r} declares causal edges but "
                        "has no causal or interventional support")
                elif (mechanism.abstraction_level == 0
                      and not mechanism.derived_from
                      and len(mechanism.laws) > 1):
                    deepen_score = 0.45
                    deepen_reason = (
                        f"multi-law mechanism {mechanism.id!r} sits at the "
                        "lowest abstraction level and has no deeper derivation")
                if deepen_score is not None:
                    questions.append(ResearchQuestion(
                        "deepen_mechanism", mechanism.id, deepen_score,
                        deepen_reason,
                        {"prediction_only": support.prediction_only,
                         "abstraction_level": mechanism.abstraction_level,
                         "derived_from": list(mechanism.derived_from)}))

        try:
            level_report = self.network.detect_inconsistencies_across_levels()
        except (ValueError, KeyError):
            level_report = None
        if level_report is not None and level_report.inconsistencies:
            conflict_targets: set[str] = set()
            for inconsistency in level_report.inconsistencies:
                conflict_targets.add(inconsistency.child_id)
                questions.append(ResearchQuestion(
                    "resolve_level_conflict", inconsistency.child_id, 0.95,
                    f"child {inconsistency.child_id!r} disagrees with parent "
                    f"{inconsistency.parent_id!r} on {inconsistency.output!r} "
                    f"(relative error {inconsistency.relative_error:.3g})",
                    {"parent": inconsistency.parent_id,
                     "output": inconsistency.output,
                     "relative_error": inconsistency.relative_error}))
            questions = [
                question for question in questions
                if not (question.kind == "cross_level_consistency"
                        and question.target in conflict_targets)
            ]


        if not self.consistency.is_consistent:
            for conflict in self.consistency.conflicts:
                questions.append(ResearchQuestion(
                    "resolve_conflict", conflict.quantity, 1.0,
                    conflict.explanation,
                    {"claim_a": conflict.claim_a, "claim_b": conflict.claim_b,
                     "z_score": conflict.z_score}))
        active = [m for m in self.network.all() if m.status == "active"]
        for i, first in enumerate(active):
            for second in active[i + 1:]:
                common_outputs = first.algebraic_outputs() & second.algebraic_outputs()
                if (common_outputs
                        and set(first.external_inputs()) == set(second.external_inputs())
                        and _mechanism_signature(first) != _mechanism_signature(second)):
                    output = sorted(common_outputs)[0]
                    questions.append(ResearchQuestion(
                        "discriminate_mechanisms", f"{first.id}|{second.id}",
                        0.82,
                        f"mechanisms {first.id!r} and {second.id!r} compete for "
                        f"output {output!r}; design an experiment to distinguish them",
                        {"output": output,
                         "shared_inputs": sorted(first.external_inputs())}))
                if (first.domain == second.domain
                        and first.algebraic_outputs().isdisjoint(
                            second.algebraic_outputs())
                        and set(first.entity_names()) & set(second.entity_names())
                        and f"{first.id}+{second.id}" not in self.network
                        and f"{second.id}+{first.id}" not in self.network):
                    questions.append(ResearchQuestion(
                        "merge_mechanisms", f"{first.id}|{second.id}", 0.35,
                        f"mechanisms {first.id!r} and {second.id!r} share "
                        "entities but produce different outputs; merge them "
                        "into one connected mechanism",
                        {"first": first.id, "second": second.id}))
                if first.domain == second.domain:
                    continue
                shared = self.network.find_shared_structure(first.id, second.id)
                substantive = bool(
                    shared.common_law_forms - {"symbolic"}
                    or shared.common_expression_shapes
                    or shared.common_dimensionless_signatures
                    or (shared.qualitative_measured
                        and shared.common_qualitative_behaviors))
                if shared.score >= self.missing_link_threshold and substantive:
                    if not self.network.has_principle(first.id, second.id):
                        questions.append(ResearchQuestion(
                            "cross_domain_unification", f"{first.id}|{second.id}",
                            min(0.95, 0.6 + 0.4 * shared.score),
                            f"shared structure between {first.id!r} and "
                            f"{second.id!r} is strong (score {shared.score:.3f}) "
                            "but no shared principle is registered",
                            {"score": shared.score,
                             "forms": sorted(shared.common_law_forms),
                             "shapes": sorted(shared.common_expression_shapes),
                             "qualitative": sorted(
                                 shared.common_qualitative_behaviors)}))
                    continue
                if 0.2 <= shared.score < self.missing_link_threshold:
                    questions.append(ResearchQuestion(
                        "investigate_shared_structure", f"{first.id}|{second.id}",
                        self.missing_link_threshold - shared.score,
                        f"possible shared principle between {first.id!r} and "
                        f"{second.id!r} is not yet established",
                        {"score": shared.score,
                         "forms": sorted(shared.common_law_forms),
                         "shapes": sorted(shared.common_expression_shapes)}))
                    for member in (first, second):
                        if signals[member.id].prediction_only:
                            questions.append(ResearchQuestion(
                                "seek_deeper_principle", member.id, 0.7,
                                f"prediction-only mechanism {member.id!r} has a "
                                f"cross-domain partner {second.id if member is first else first!r} "
                                f"(score {shared.score:.3f}); seek a deeper principle",
                                {"partner": (second.id if member is first else first.id),
                                 "score": shared.score}))

        if self.self_model is not None and self.memory is not None:
            self.self_model.update(self.network, self.memory)
            covered = {(question.kind, question.target) for question in questions}
            for gap in self.self_model.gaps():
                kind = str(gap.get("kind", ""))
                target = gap.get("target")
                if not isinstance(target, str) or target not in self.network:
                    continue
                if kind not in {"no_validity", "prediction_only",
                                "representation_gap"}:
                    continue
                if kind == "representation_gap":
                    if ("change_representation", target) in covered:
                        continue
                    questions.append(ResearchQuestion(
                        "change_representation", target, 0.9,
                        f"representation gap for {target!r}: "
                        f"{gap.get('reason', kind)}",
                        {"gap": gap}))
                    continue
                if kind == "prediction_only" and any(
                        question.target == target
                        and question.kind in {"deepen_mechanism",
                                              "seek_deeper_principle",
                                              "cross_domain_unification"}
                        for question in questions):
                    continue
                if ("metacognitive_gap", target) in covered:
                    continue
                questions.append(ResearchQuestion(
                    "metacognitive_gap", target, 0.8,
                    f"known gap for {target!r}: {gap.get('reason', kind)}",
                    {"gap": gap}))

        questions = self._deduplicate(questions)
        questions.sort(key=lambda question: (-question.score, question.target, question.kind))
        return questions

    @staticmethod
    def _deduplicate(questions: list[ResearchQuestion]) -> list[ResearchQuestion]:
        """Keep the highest-scoring question per (kind, target)."""
        best: dict[tuple[str, str], ResearchQuestion] = {}
        for question in questions:
            key = (question.kind, question.target)
            current = best.get(key)
            if current is None or question.score > current.score:
                best[key] = question
        return list(best.values())

    def next_question(self) -> ResearchQuestion | None:
        questions = self.questions()
        return questions[0] if questions else None

    def to_dict(self) -> dict[str, Any]:
        return {"questions": [question.to_dict() for question in self.questions()]}


def _mechanism_signature(mechanism: Any) -> set[tuple[str, str]]:
    return {
        (law.form, str(expression))
        for law in mechanism.laws
        for expression in law.expressions.values()
    }
