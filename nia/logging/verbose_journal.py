"""Human-readable and machine-readable research journal.

Every record carries a human sentence and a structured payload.  The human
form is written to a plain log, the structured form to a JSONL sidecar; both
are append-only and flushed immediately so a long autonomous run can be
inspected while it is still running.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TextIO


@dataclass(frozen=True)
class VerboseRecord:
    timestamp: str
    cycle: int
    phase: str
    kind: str
    target: str | None
    human: str
    structured: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "cycle": self.cycle,
            "phase": self.phase,
            "kind": self.kind,
            "target": self.target,
            "human": self.human,
            "structured": dict(self.structured),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


class VerboseJournal:
    """Append-only journal with a human log and a JSONL sidecar."""

    def __init__(self, path: Path | None = None,
                 stream: TextIO | None = None,
                 clock: Callable[[], datetime] | None = None,
                 max_records: int | None = 10000) -> None:
        if max_records is not None and max_records < 1:
            raise ValueError("max_records must be positive")
        self.max_records = max_records
        self.path = path
        self.stream = stream
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._human: TextIO | None = None
        self._jsonl: TextIO | None = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._human = path.open("a", encoding="utf-8")
            self._jsonl = path.with_suffix(".jsonl").open("a", encoding="utf-8")
        self.cycle = 0
        self.records: list[VerboseRecord] = []

    def start_cycle(self, cycle: int) -> None:
        if cycle < 0:
            raise ValueError("cycle must be non-negative")
        self.cycle = cycle

    def record(self, phase: str, kind: str,
               target: str | None = None, human: str = "",
               **structured: Any) -> VerboseRecord:
        record = VerboseRecord(
            timestamp=self._clock().isoformat(),
            cycle=self.cycle,
            phase=phase,
            kind=kind,
            target=target,
            human=human,
            structured=dict(structured),
        )
        self.records.append(record)
        if self.max_records is not None and len(self.records) > self.max_records:
            del self.records[: len(self.records) - self.max_records]
        prefix = f"{record.timestamp} [cycle {record.cycle}] "
        suffix = f" {record.target}" if record.target else ""
        line = f"{prefix}{record.phase}/{record.kind}{suffix}: {record.human}"
        for handle in (self._human, self.stream):
            if handle is not None:
                handle.write(line + "\n")
                handle.flush()
        if self._jsonl is not None:
            self._jsonl.write(record.to_json() + "\n")
            self._jsonl.flush()
        return record

    def step(self, step: dict[str, Any]) -> VerboseRecord:
        kind = str(step.get("kind", "?"))
        target = step.get("target")
        status = str(step.get("status", "?"))
        summary = str(step.get("summary", ""))
        approved = bool(step.get("approved", True))
        human = (f"{status} ({'approved' if approved else 'denied'}) "
                 f"| {summary}")
        return self.record("step", kind, target, human, step=dict(step))

    def understanding(self, payload: dict[str, Any]) -> VerboseRecord:
        human = (
            f"mechanisms={payload.get('mechanisms')} "
            f"understood={payload.get('mechanisms_understood')} "
            f"not_understood={payload.get('mechanisms_not_understood')} "
            f"refuted_mechanisms={payload.get('mechanisms_refuted')} "
            f"evidence={payload.get('evidence_items')} "
            f"predictions={payload.get('predictions')} "
            f"supported={payload.get('supported_predictions')} "
            f"refuted={payload.get('refuted_predictions')} "
            f"inconclusive={payload.get('inconclusive_predictions')} "
            f"mean_rel_uncertainty="
            f"{payload.get('mean_parameter_relative_uncertainty')}")
        return self.record("understanding", "snapshot", None, human,
                           snapshot=dict(payload))

    def question(self, question: Any) -> VerboseRecord:
        kind = str(getattr(question, "kind", "?"))
        target = getattr(question, "target", None)
        rationale = str(getattr(question, "rationale", ""))
        score = getattr(question, "score", None)
        human = f"selected {kind} for {target} (score={score}): {rationale}"
        return self.record("question", kind, target, human,
                           question=_as_dict(question))

    def hypotheses(self, hypotheses: list[dict[str, Any]]) -> VerboseRecord:
        human = f"generated {len(hypotheses)} competing hypotheses"
        return self.record("hypotheses", "candidates", None, human,
                           hypotheses=list(hypotheses))

    def rejection(self, kind: str, target: str, reason: str) -> VerboseRecord:
        return self.record("rejection", kind, target,
                           f"rejected {kind}: {reason}", reason=reason)

    def uncertainty(self, target: str, value: float,
                    reason: str = "") -> VerboseRecord:
        return self.record("uncertainty", "estimate", target,
                           f"uncertainty={value:.6g} {reason}".strip(),
                           value=value, reason=reason)

    def network_update(self, mechanism_id: str, action: str,
                       detail: str = "") -> VerboseRecord:
        return self.record("update", action, mechanism_id,
                           f"{action}: {detail}".strip(),
                           action=action, detail=detail)

    def next_question(self, question: Any) -> VerboseRecord:
        kind = str(getattr(question, "kind", "?"))
        target = getattr(question, "target", None)
        rationale = str(getattr(question, "rationale", ""))
        score = getattr(question, "score", None)
        human = f"next {kind} for {target} (score={score}): {rationale}"
        return self.record("next_question", kind, target, human,
                           question=_as_dict(question))

    def close(self) -> None:
        for handle in (self._human, self._jsonl):
            if handle is not None and not handle.closed:
                handle.close()

    def __enter__(self) -> "VerboseJournal":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return dict(to_dict())
    return {"value": repr(value)}
