"""Safe autonomous research: journal, checkpoints, approvals and idempotency.

The autonomous session repeatedly executes the agenda's next question.  Every
decision and outcome is written to an append-only SQLite journal; completed
tasks are checkpointed and skipped on resume.  External experiment adapters
require an explicit approval decision (the default policy denies them), and a
kill-switch callback plus step/time limits bound every run.

This module does not add storage capacity.  The journal is a small audit trail
for decisions and task identities; full evidence remains outside the archive.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from ..consistency.checker import ConsistencyReport
from ..core.mechanism import Mechanism
from ..core.network import MechanismNetwork
from ..memory.store import MemoryStore
from ..resources import ResourceError, ResourceGovernor
from .agenda import ResearchAgenda, ResearchQuestion
from .execution import ExperimentAdapter, ResearchExecutor, ResearchOutcome


@dataclass
class AuditEvent:
    event_id: int
    timestamp: str
    kind: str
    task_id: str | None
    target: str | None
    status: str
    detail: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "kind": self.kind,
            "task_id": self.task_id,
            "target": self.target,
            "status": self.status,
            "detail": self.detail,
            "payload": self.payload,
        }


class ResearchJournal:
    """Append-only audit events plus idempotent completed-task checkpoints."""

    _QUEUE_STATES = {"queued", "started", "completed", "blocked",
                     "needs_review", "cancelled"}

    def __init__(self, path: str | Path = ":memory:") -> None:
        self._conn = sqlite3.connect(str(path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                kind TEXT NOT NULL,
                task_id TEXT,
                target TEXT,
                status TEXT NOT NULL,
                detail TEXT NOT NULL,
                payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS completed_tasks (
                task_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                summary TEXT NOT NULL,
                completed_at TEXT NOT NULL,
                payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS task_queue (
                task_id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                target TEXT NOT NULL,
                priority REAL NOT NULL,
                state TEXT NOT NULL,
                question TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                detail TEXT NOT NULL DEFAULT ''
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def record(self, kind: str, task_id: str | None, target: str | None,
               status: str, detail: str,
               payload: dict[str, Any] | None = None) -> AuditEvent:
        timestamp = datetime.now(timezone.utc).isoformat()
        encoded = json.dumps(payload or {}, sort_keys=True, default=str)
        cursor = self._conn.execute(
            """INSERT INTO events
               (timestamp, kind, task_id, target, status, detail, payload)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (timestamp, kind, task_id, target, status, detail, encoded))
        self._conn.commit()
        return AuditEvent(
            event_id=int(cursor.lastrowid or 0),
            timestamp=timestamp, kind=kind, task_id=task_id, target=target,
            status=status, detail=detail, payload=dict(payload or {}))

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> AuditEvent:
        return AuditEvent(
            event_id=row["event_id"], timestamp=row["timestamp"],
            kind=row["kind"], task_id=row["task_id"], target=row["target"],
            status=row["status"], detail=row["detail"],
            payload=json.loads(row["payload"]))

    def events(self, limit: int | None = None) -> list[AuditEvent]:
        sql = "SELECT * FROM events ORDER BY event_id"
        args: tuple[Any, ...] = ()
        if limit is not None:
            if limit < 0:
                raise ValueError("limit must be non-negative")
            sql += " LIMIT ?"
            args = (limit,)
        return [self._row_to_event(row)
                for row in self._conn.execute(sql, args)]

    def recent_events(self, limit: int = 20) -> list[AuditEvent]:
        """Return the newest ``limit`` events in chronological order."""
        if limit < 0:
            raise ValueError("limit must be non-negative")
        rows = self._conn.execute(
            "SELECT * FROM events ORDER BY event_id DESC LIMIT ?",
            (limit,)).fetchall()
        return [self._row_to_event(row) for row in reversed(rows)]

    def mark_completed(self, task_id: str, status: str, summary: str,
                       payload: dict[str, Any] | None = None) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """INSERT INTO completed_tasks
               (task_id, status, summary, completed_at, payload)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(task_id) DO UPDATE SET
                 status=excluded.status, summary=excluded.summary,
                 completed_at=excluded.completed_at, payload=excluded.payload""",
            (task_id, status, summary, now,
             json.dumps(payload or {}, sort_keys=True, default=str)))
        self._conn.execute(
            "UPDATE task_queue SET state = 'completed', updated_at = ? WHERE task_id = ?",
            (now, task_id))
        self._conn.commit()

    def is_completed(self, task_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM completed_tasks WHERE task_id = ?", (task_id,)).fetchone()
        return row is not None

    def completed_task_ids(self) -> set[str]:
        return {row["task_id"] for row in
                self._conn.execute("SELECT task_id FROM completed_tasks")}

    def get_completed(self, task_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM completed_tasks WHERE task_id = ?", (task_id,)).fetchone()
        if row is None:
            return None
        return {"task_id": row["task_id"], "status": row["status"],
                "summary": row["summary"], "completed_at": row["completed_at"],
                "payload": json.loads(row["payload"])}

    # -- persistent queue ----------------------------------------------------
    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "task_id": row["task_id"], "kind": row["kind"],
            "target": row["target"], "priority": float(row["priority"]),
            "state": row["state"], "question": json.loads(row["question"]),
            "created_at": row["created_at"], "updated_at": row["updated_at"],
            "detail": row["detail"],
        }

    def enqueue(self, question: ResearchQuestion,
                state: str = "queued", detail: str = "") -> bool:
        task_id = task_id_for_question(question)
        if self.is_completed(task_id):
            return False
        if state not in self._QUEUE_STATES:
            raise ValueError(f"unknown queue state {state!r}")
        existing = self.queue_item(task_id)
        if existing is not None:
            if existing["state"] == "cancelled":
                self.requeue(task_id, "reopened: question is in the current agenda")
                return True
            return False
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """INSERT INTO task_queue
               (task_id, kind, target, priority, state, question,
                created_at, updated_at, detail)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (task_id, question.kind, question.target, float(question.score),
             state, json.dumps(question.to_dict(), sort_keys=True, default=str),
             now, now, detail))
        self._conn.commit()
        return True

    def queue_item(self, task_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM task_queue WHERE task_id = ?", (task_id,)).fetchone()
        return None if row is None else self._row_to_task(row)

    def queue_items(self, states: set[str] | None = None) -> list[dict[str, Any]]:
        if states is None:
            rows = list(self._conn.execute(
                "SELECT * FROM task_queue ORDER BY priority DESC, created_at ASC"))
        elif not states:
            return []
        else:
            placeholders = ",".join("?" for _ in states)
            rows = list(self._conn.execute(
                f"SELECT * FROM task_queue WHERE state IN ({placeholders}) "
                "ORDER BY priority DESC, created_at ASC",
                tuple(sorted(states))))
        return [self._row_to_task(row) for row in rows]

    def next_queued(self) -> dict[str, Any] | None:
        items = self.queue_items({"queued"})
        return items[0] if items else None

    def set_queue_state(self, task_id: str, state: str, detail: str = "") -> None:
        if state not in self._QUEUE_STATES:
            raise ValueError(f"unknown queue state {state!r}")
        now = datetime.now(timezone.utc).isoformat()
        cursor = self._conn.execute(
            "UPDATE task_queue SET state = ?, updated_at = ?, detail = ? "
            "WHERE task_id = ?", (state, now, detail, task_id))
        self._conn.commit()
        if cursor.rowcount == 0:
            raise KeyError(task_id)

    def mark_started(self, task_id: str, detail: str = "") -> None:
        self.set_queue_state(task_id, "started", detail)

    def mark_blocked(self, task_id: str, detail: str = "") -> None:
        self.set_queue_state(task_id, "blocked", detail)

    def mark_needs_review(self, task_id: str, detail: str = "") -> None:
        self.set_queue_state(task_id, "needs_review", detail)

    def resolve_review(self, task_id: str, approve: bool, detail: str = "") -> None:
        self.set_queue_state(task_id, "queued" if approve else "blocked", detail)

    def requeue(self, task_id: str, detail: str = "") -> None:
        self.set_queue_state(task_id, "queued", detail)

    def queue_stats(self) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT state, COUNT(*) AS n FROM task_queue GROUP BY state")
        return {row["state"]: int(row["n"]) for row in rows}

    def stats(self) -> dict[str, int]:
        events = self._conn.execute("SELECT COUNT(*) AS n FROM events").fetchone()["n"]
        completed = self._conn.execute(
            "SELECT COUNT(*) AS n FROM completed_tasks").fetchone()["n"]
        return {"events": int(events), "completed_tasks": int(completed)}

    def __enter__(self) -> "ResearchJournal":
        return self

    def __exit__(self, exc_type: type[BaseException] | None,
                 exc: BaseException | None, tb: Any) -> None:
        self.close()


@dataclass(frozen=True)
class ApprovalDecision:
    approved: bool
    reason: str


class ApprovalPolicy(Protocol):
    def decide(self, question: ResearchQuestion,
               adapter: ExperimentAdapter) -> ApprovalDecision: ...


@dataclass(frozen=True)
class DenyExternalActions:
    """Default policy: internal adapters are allowed, external actions are not."""

    allow_external: bool = False

    def decide(self, question: ResearchQuestion,
               adapter: ExperimentAdapter) -> ApprovalDecision:
        if not getattr(adapter, "is_external", False):
            return ApprovalDecision(True, "internal adapter")
        if question.kind not in {"gather_evidence", "test_prediction", "repair",
                                 "reduce_uncertainty",
                                 "falsify_aggressively"}:
            return ApprovalDecision(True, "task has no external experiment effect")
        if self.allow_external:
            return ApprovalDecision(True, "external actions explicitly allowed")
        return ApprovalDecision(False, "external action requires explicit approval")


@dataclass(frozen=True)
class FileStopSwitch:
    """Kill switch: the session stops as soon as the file exists."""

    path: Path

    def __call__(self) -> bool:
        return self.path.exists()


@dataclass
class SessionResult:
    steps: list[dict[str, Any]]
    stopped_because: str
    completed: int
    blocked: int
    duration_seconds: float
    audit_events: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "stopped_because": self.stopped_because,
            "completed": self.completed,
            "blocked": self.blocked,
            "duration_seconds": self.duration_seconds,
            "audit_events": self.audit_events,
        }


def task_id_for_question(question: ResearchQuestion) -> str:
    payload = {"kind": question.kind, "target": question.target,
               "details": question.details}
    raw = json.dumps(payload, sort_keys=True, default=str)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{question.kind}:{question.target}:{digest}"


def load_network_from_memory(memory: MemoryStore,
                             network: MechanismNetwork | None = None) -> MechanismNetwork:
    """Rebuild an active network from persisted tier 1-3 mechanisms."""
    network = network or MechanismNetwork()
    for tier in (1, 2, 3):
        for item in memory.items_in_tier(tier):
            if item.kind != "mechanism":
                continue
            mechanism = Mechanism.from_dict(item.payload)
            if mechanism.status != "active" or mechanism.id in network:
                continue
            network.add(mechanism)
    return network


class AutonomousResearcher:
    """Execute agenda questions with audit, checkpoints and approval gates."""

    def __init__(
        self,
        network: MechanismNetwork,
        memory: MemoryStore,
        adapter: ExperimentAdapter,
        journal: ResearchJournal,
        governor: ResourceGovernor | None = None,
        approval: ApprovalPolicy | None = None,
        consistency: ConsistencyReport | None = None,
        rng: np.random.Generator | None = None,
        max_steps: int = 10,
        max_seconds: float = 300.0,
        stop_requested: Callable[[], bool] | None = None,
    ) -> None:
        if max_steps < 0:
            raise ValueError("max_steps must be non-negative")
        if max_seconds <= 0.0:
            raise ValueError("max_seconds must be positive")
        self.network = network
        self.memory = memory
        self.adapter = adapter
        self.journal = journal
        self.governor = governor or ResourceGovernor()
        self.approval = approval or DenyExternalActions()
        self.max_steps = max_steps
        self.max_seconds = max_seconds
        self.stop_requested = stop_requested or (lambda: False)
        self.agenda = ResearchAgenda(network, consistency)
        self.executor = ResearchExecutor(network, memory, adapter, rng=rng)

    def _select_question(self, attempted: set[str]) -> ResearchQuestion | None:
        for question in self.agenda.questions():
            task_id = task_id_for_question(question)
            if task_id in attempted:
                continue
            if self.journal.is_completed(task_id):
                continue
            return question
        return None

    def run(self, max_steps: int | None = None,
            max_seconds: float | None = None) -> SessionResult:
        limit = self.max_steps if max_steps is None else max_steps
        duration_limit = self.max_seconds if max_seconds is None else max_seconds
        if limit < 0:
            raise ValueError("max_steps must be non-negative")
        if duration_limit <= 0.0:
            raise ValueError("max_seconds must be positive")
        started = time.monotonic()
        attempted: set[str] = set()
        steps: list[dict[str, Any]] = []
        completed = 0
        blocked = 0
        reason = "max_steps"
        for _ in range(limit):
            if self.stop_requested():
                reason = "kill_switch"
                break
            if time.monotonic() - started >= duration_limit:
                reason = "time_budget"
                break
            try:
                self.memory.enforce_budget(self.governor)
            except ResourceError as exc:
                self.journal.record("resource", None, None, "blocked", str(exc))
                reason = "resource_budget"
                break
            question = self._select_question(attempted)
            if question is None:
                reason = "no_unattempted_question"
                break
            task_id = task_id_for_question(question)
            attempted.add(task_id)
            decision = self.approval.decide(question, self.adapter)
            self.journal.record(
                "approval", task_id, question.target,
                "approved" if decision.approved else "denied",
                decision.reason, question.to_dict())
            step = {"task_id": task_id, "kind": question.kind,
                    "target": question.target, "rationale": question.rationale,
                    "approved": decision.approved,
                    "approval_reason": decision.reason}
            if not decision.approved:
                step.update({"status": "blocked", "summary": decision.reason})
                steps.append(step)
                blocked += 1
                continue
            outcome: ResearchOutcome = self.executor.execute(question)
            self.journal.record("task", task_id, question.target, outcome.status,
                                outcome.summary, outcome.to_dict())
            step.update({"status": outcome.status, "summary": outcome.summary,
                         "evidence_id": outcome.evidence_id,
                         "outcome": outcome.to_dict()})
            steps.append(step)
            if outcome.status in {"completed", "supported", "refuted"}:
                self.journal.mark_completed(task_id, outcome.status,
                                            outcome.summary, outcome.to_dict())
                completed += 1
            else:
                blocked += 1
        else:
            reason = "max_steps"
        duration = time.monotonic() - started
        return SessionResult(
            steps=steps,
            stopped_because=reason,
            completed=completed,
            blocked=blocked,
            duration_seconds=float(duration),
            audit_events=self.journal.stats()["events"],
        )
