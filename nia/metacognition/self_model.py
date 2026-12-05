"""Explicit model of the system's own limits and current gaps.

The self model does not store data.  It stores references and reasons: which
mechanisms have no evidence, which predictions failed, which mechanisms remain
untested, and which tasks were blocked.  ``gaps()`` turns those references into
concrete questions for the agenda.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from ..core.network import MechanismNetwork
from ..memory.store import MemoryStore
from ..resources import ResourceGovernor
from .understanding_assessment import support_signals

if TYPE_CHECKING:
    from ..research.autonomy import ResearchJournal


@dataclass
class SelfModel:
    known_unknowns: list[dict[str, Any]] = field(default_factory=list)
    unresolved_conflicts: list[dict[str, Any]] = field(default_factory=list)
    failed_predictions: list[str] = field(default_factory=list)
    untested_mechanisms: list[str] = field(default_factory=list)
    resource_limits: dict[str, Any] = field(default_factory=dict)
    updated_at: str = ""

    def update(self, network: MechanismNetwork, memory: MemoryStore,
               journal: ResearchJournal | None = None,
               governor: ResourceGovernor | None = None) -> None:
        mechanisms = list(network.all())
        known: list[dict[str, Any]] = []
        conflicts: list[dict[str, Any]] = []
        failed: list[str] = []
        untested: list[str] = []
        for mechanism in mechanisms:
            if not mechanism.evidence_ids:
                known.append({
                    "kind": "no_evidence",
                    "target": mechanism.id,
                    "reason": "mechanism has no recorded evidence"})
            if not mechanism.validity_conditions:
                known.append({
                    "kind": "no_validity",
                    "target": mechanism.id,
                    "reason": "mechanism has no validity conditions"})
            if not mechanism.predictions:
                known.append({
                    "kind": "no_predictions",
                    "target": mechanism.id,
                    "reason": "mechanism has no falsifiable predictions"})
            if mechanism.counter_evidence:
                conflicts.append({
                    "kind": "counter_evidence",
                    "target": mechanism.id,
                    "reason": (
                        f"{len(mechanism.counter_evidence)} counter-evidence "
                        "item(s) contradict the mechanism")})
            refuted = [prediction for prediction in mechanism.predictions
                       if prediction.status == "refuted"]
            if refuted:
                failed.append(mechanism.id)
                conflicts.append({
                    "kind": "refuted_prediction",
                    "target": mechanism.id,
                    "reason": refuted[0].statement})
            if not any(prediction.status in {"supported", "refuted"}
                       for prediction in mechanism.predictions):
                untested.append(mechanism.id)
            if support_signals(mechanism, memory).prediction_only:
                known.append({
                    "kind": "prediction_only",
                    "target": mechanism.id,
                    "reason": (
                        "predictions are supported but no causal, "
                        "interventional, transfer, derivation or compression "
                        "support exists")})
        if journal is not None:
            for event in journal.recent_events(50):
                if event.status in {"blocked", "needs_review"}:
                    conflicts.append({
                        "kind": "blocked_task",
                        "target": event.target,
                        "reason": event.detail})
        for item in memory.items_in_tier(3):
            if item.kind == "observation_gap":
                known.append({
                    "kind": "unexplained_observation",
                    "target": item.name,
                    "reason": str(item.payload.get(
                        "reason", "an observation could not be explained"))})
            elif item.kind == "representation_gap":
                known.append({
                    "kind": "representation_gap",
                    "target": item.name,
                    "reason": str(item.payload.get(
                        "reason", "the current representation is insufficient"))})
        self.known_unknowns = _dedupe(known)[:50]
        self.unresolved_conflicts = _dedupe(conflicts)[:50]
        self.failed_predictions = sorted(set(failed))[:50]
        self.untested_mechanisms = sorted(set(untested))[:50]
        self.resource_limits = governor.usage() if governor is not None else {}
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def gaps(self) -> list[dict[str, Any]]:
        gaps: list[dict[str, Any]] = []
        gaps.extend(self.known_unknowns)
        gaps.extend(self.unresolved_conflicts)
        for mechanism_id in self.failed_predictions:
            gaps.append({"kind": "failed_prediction",
                         "target": mechanism_id,
                         "reason": "a prediction was refuted"})
        for mechanism_id in self.untested_mechanisms:
            gaps.append({"kind": "untested_mechanism",
                         "target": mechanism_id,
                         "reason": "no prediction has been supported or refuted"})
        return _dedupe(gaps)[:50]

    def to_dict(self) -> dict[str, Any]:
        return {
            "known_unknowns": list(self.known_unknowns),
            "unresolved_conflicts": list(self.unresolved_conflicts),
            "failed_predictions": list(self.failed_predictions),
            "untested_mechanisms": list(self.untested_mechanisms),
            "resource_limits": dict(self.resource_limits),
            "updated_at": self.updated_at,
            "gaps": self.gaps(),
        }


def _dedupe(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, Any, Any]] = set()
    result: list[dict[str, Any]] = []
    for item in items:
        key = (item.get("kind"), item.get("target"), item.get("reason"))
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result
