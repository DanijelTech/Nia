"""Route metacognitive gaps to concrete research actions.

A gap is not a question yet.  The router maps it to an action and then to a
``ResearchQuestion`` with the right kind.  Unknown gaps are reported as
``investigate`` rather than silently dropped or turned into a generic task.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class GapAction:
    gap_kind: str
    target: str
    action: str
    question_kind: str
    rationale: str
    priority: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gap_kind": self.gap_kind,
            "target": self.target,
            "action": self.action,
            "question_kind": self.question_kind,
            "rationale": self.rationale,
            "priority": self.priority,
            "details": dict(self.details),
        }

    def to_question(self) -> Any:
        from ..research.agenda import ResearchQuestion

        details = dict(self.details)
        if self.question_kind == "metacognitive_gap":
            details.setdefault("gap", {
                "kind": self.gap_kind,
                "target": self.target,
                "reason": self.rationale,
            })
        return ResearchQuestion(
            self.question_kind, self.target, self.priority,
            self.rationale, details)


_ROUTES: dict[str, tuple[str, str, float]] = {
    "no_validity": ("fill_validity", "metacognitive_gap", 0.8),
    "prediction_only": ("deepen", "deepen_mechanism", 0.9),
    "no_predictions": ("derive_predictions", "derive_predictions", 0.9),
    "no_evidence": ("gather_evidence", "gather_evidence", 0.8),
    "untested_mechanism": ("test_prediction", "test_prediction", 0.7),
    "refuted_prediction": ("repair", "repair", 1.0),
    "failed_prediction": ("repair", "repair", 1.0),
    "counter_evidence": ("repair", "repair", 0.9),
    "representation_gap": ("change_representation", "change_representation", 0.9),
    "unexplained_observation": ("new_measurement", "gather_evidence", 0.8),
    "blocked_task": ("review", "metacognitive_gap", 0.6),
}


def route_gap(gap: Mapping[str, Any]) -> GapAction:
    kind = str(gap.get("kind", ""))
    target = str(gap.get("target", ""))
    if not target:
        raise ValueError("gap must declare a target")
    action, question_kind, priority = _ROUTES.get(
        kind, ("investigate", "metacognitive_gap", 0.5))
    rationale = str(gap.get("reason", "")) or f"unresolved gap {kind!r}"
    return GapAction(
        gap_kind=kind, target=target, action=action,
        question_kind=question_kind, rationale=rationale,
        priority=priority, details={"gap": dict(gap)})


def route_gaps(gaps: Sequence[Mapping[str, Any]]) -> list[GapAction]:
    actions: list[GapAction] = []
    seen: set[tuple[str, str]] = set()
    for gap in gaps:
        try:
            action = route_gap(gap)
        except ValueError:
            continue
        key = (action.action, action.target)
        if key in seen:
            continue
        seen.add(key)
        actions.append(action)
    actions.sort(key=lambda item: (-item.priority, item.action, item.target))
    return actions
