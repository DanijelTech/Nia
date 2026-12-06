"""Propose experiments, mental experiments and measurements for a domain."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..experiment import design_discrimination, shared_input_bounds
from .session import DomainSession


@dataclass(frozen=True)
class ExperimentProposal:
    kind: str
    target: str
    description: str
    rationale: str
    priority: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "target": self.target,
            "description": self.description,
            "rationale": self.rationale,
            "priority": self.priority,
            "details": dict(self.details),
        }


class ExperimentProposer:
    def __init__(self, max_proposals: int = 20) -> None:
        if max_proposals < 1:
            raise ValueError("max_proposals must be positive")
        self.max_proposals = max_proposals

    def propose(self, session: DomainSession) -> list[ExperimentProposal]:
        proposals: list[ExperimentProposal] = []
        seen: set[tuple[str, str]] = set()
        active = [m for m in session.mechanisms if m.status == "active"]
        for mechanism in active:
            if len(proposals) >= self.max_proposals:
                break
            try:
                falsifying_plan = mechanism.generate_falsifying_conditions()
            except Exception:
                falsifying_plan = None
            if falsifying_plan is not None:
                for condition in falsifying_plan.conditions[:4]:
                    key = ("validity", mechanism.id)
                    if key in seen:
                        break
                    seen.add(key)
                    proposals.append(ExperimentProposal(
                        "validity", mechanism.id,
                        condition.description,
                        "falsifying condition derived from the mechanism",
                        0.85, condition.to_dict()))
                    break
            if (mechanism.qualitative_relations
                    and not mechanism.algebraic_outputs()):
                key = ("quantify", mechanism.id)
                if key not in seen:
                    seen.add(key)
                    proposals.append(ExperimentProposal(
                        "quantify", mechanism.id,
                        "measure the related quantities to quantify "
                        f"{mechanism.id}",
                        "qualitative relation has no quantitative law yet",
                        0.8,
                        {"relations": [
                            relation.to_dict()
                            for relation in mechanism.qualitative_relations]}))
            if mechanism.predictions:
                prediction = mechanism.predictions[0]
                inputs = dict(prediction.inputs)
                if inputs:
                    name = sorted(inputs)[0]
                    counterfactual = dict(inputs)
                    counterfactual[name] = float(inputs[name]) * 1.1
                    key = ("mental", mechanism.id)
                    if key not in seen:
                        seen.add(key)
                        proposals.append(ExperimentProposal(
                            "mental", mechanism.id,
                            f"what if {name} changes from {inputs[name]:g} "
                            f"to {counterfactual[name]:g}?",
                            "counterfactual question about a declared prediction",
                            0.6, {"factual": inputs,
                                  "counterfactual": counterfactual}))
        for first_index, first in enumerate(active):
            for second in active[first_index + 1:]:
                if len(proposals) >= self.max_proposals:
                    break
                common = first.algebraic_outputs() & second.algebraic_outputs()
                if not common or set(first.external_inputs()) != set(
                        second.external_inputs()):
                    continue
                bounds = shared_input_bounds(
                    [first, second], sorted(first.external_inputs()))
                if bounds is None:
                    continue
                try:
                    discrimination = design_discrimination(
                        [first, second], bounds, sorted(common)[0],
                        n_candidates=64, n_samples=32, top_k=1)
                except (ValueError, KeyError):
                    continue
                if not discrimination.points:
                    continue
                key = ("discriminate", f"{first.id}|{second.id}")
                if key in seen:
                    continue
                seen.add(key)
                proposals.append(ExperimentProposal(
                    "discriminate", key[1],
                    f"measure at {discrimination.points[0].point} to distinguish "
                    f"{first.id} from {second.id}",
                    "structural expected information gain",
                    0.9, discrimination.points[0].to_dict()))
        for query in session.metadata.get("next_queries", []):
            if len(proposals) >= self.max_proposals:
                break
            key = ("search", str(query))
            if key in seen:
                continue
            seen.add(key)
            proposals.append(ExperimentProposal(
                "search", str(query),
                f"search for {query}",
                "induction strategies were exhausted; gather a different "
                "source instead of repeating the same pages",
                0.95, {"query": str(query)}))
        for gap in session.gaps:
            if len(proposals) >= self.max_proposals:
                break
            target = str(gap.get("target", session.id))
            if gap.get("kind") == "strategy_exhausted":
                key = ("review", session.name)
                if key not in seen:
                    seen.add(key)
                    proposals.append(ExperimentProposal(
                        "review", session.name,
                        f"read a review article about {session.name}",
                        "numeric-table and claim induction failed; seek "
                        "definitions and known laws in a review source",
                        0.9, {"gap": dict(gap)}))
            key = ("measure", target)
            if key in seen:
                continue
            seen.add(key)
            proposals.append(ExperimentProposal(
                "measure", target,
                f"find a measurement for {target}",
                str(gap.get("reason", "unresolved domain gap")),
                0.7, {"gap": dict(gap)}))
        proposals.sort(key=lambda item: (-item.priority, item.kind, item.target))
        return proposals[:self.max_proposals]
