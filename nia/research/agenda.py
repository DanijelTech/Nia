"""Autonomous research agenda: choose the next question from the network.

The agenda is deterministic and rule-based.  It inspects mechanism status,
evidence, predictions, parameter uncertainty, cross-domain similarity and
unresolved consistency conflicts, then ranks the next research actions.  No
language model or opaque heuristic is involved.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..consistency.checker import ConsistencyReport
from ..core.network import MechanismNetwork
from ..memory.store import MemoryStore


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
                 clock: Callable[[], float] = time.time) -> None:
        if evidence_max_age_seconds is not None:
            if evidence_max_age_seconds <= 0.0:
                raise ValueError("evidence_max_age_seconds must be positive")
            if memory is None:
                raise ValueError(
                    "evidence staleness needs a memory store")
        self.network = network
        self.consistency = consistency or ConsistencyReport([], 0, 0)
        self.uncertainty_threshold = uncertainty_threshold
        self.missing_link_threshold = missing_link_threshold
        self.memory = memory
        self.evidence_max_age_seconds = evidence_max_age_seconds
        self.clock = clock

    def questions(self) -> list[ResearchQuestion]:
        questions: list[ResearchQuestion] = []
        for mechanism in self.network.all():
            if mechanism.status == "invalidated":
                questions.append(ResearchQuestion(
                    "repair", mechanism.id, 1.0,
                    f"mechanism {mechanism.id!r} is invalidated and must be repaired",
                    {"invalidated_by": mechanism.invalidated_by}))
            if not mechanism.evidence_ids:
                questions.append(ResearchQuestion(
                    "gather_evidence", mechanism.id, 0.8,
                    f"mechanism {mechanism.id!r} has no recorded evidence",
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
                        "gather_evidence", mechanism.id, 0.7,
                        f"evidence for {mechanism.id!r} is older than "
                        f"{self.evidence_max_age_seconds:g} seconds",
                        {"stale_bucket": bucket}))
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
                    "test_prediction", mechanism.id, 0.75,
                    f"mechanism {mechanism.id!r} has untested predictions",
                    {"predictions": untested}))
            if not mechanism.predictions:
                questions.append(ResearchQuestion(
                    "derive_predictions", mechanism.id, 0.95,
                    f"mechanism {mechanism.id!r} has no falsifiable predictions",
                    {}))
            if (mechanism.predictions
                    and not any("aggressive falsification" in limitation
                                for limitation in mechanism.limitations)):
                questions.append(ResearchQuestion(
                    "falsify_aggressively", mechanism.id, 0.72,
                    f"mechanism {mechanism.id!r} has predictions but no "
                    "aggressive falsification search",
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
                        min(0.9, worst[1] / (2.0 * self.uncertainty_threshold)),
                        f"parameter {worst[0]!r} of {mechanism.id!r} has relative "
                        f"uncertainty {worst[1]:.3g}",
                        {"parameter": worst[0], "relative_uncertainty": worst[1]}))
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
                if first.domain == second.domain:
                    continue
                shared = self.network.find_shared_structure(first.id, second.id)
                if 0.2 <= shared.score < self.missing_link_threshold:
                    questions.append(ResearchQuestion(
                        "investigate_shared_structure", f"{first.id}|{second.id}",
                        self.missing_link_threshold - shared.score,
                        f"possible shared principle between {first.id!r} and "
                        f"{second.id!r} is not yet established",
                        {"score": shared.score,
                         "forms": sorted(shared.common_law_forms),
                         "shapes": sorted(shared.common_expression_shapes)}))
        questions.sort(key=lambda question: (-question.score, question.target, question.kind))
        return questions

    def next_question(self) -> ResearchQuestion | None:
        questions = self.questions()
        return questions[0] if questions else None

    def to_dict(self) -> dict[str, Any]:
        return {"questions": [question.to_dict() for question in self.questions()]}
