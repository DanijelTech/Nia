"""Persistent research scheduler with crash recovery and human review.

The scheduler keeps a priority queue of research questions in the journal.
Each cycle it merges newly generated agenda questions, picks the highest
priority queued task and executes it through the approved research executor.

On restart, tasks that were started but not completed are recovered:

* internal tasks are safe to retry and are requeued;
* external tasks are never retried automatically; they move to
  ``needs_review`` until a human approves or rejects them.

The queue, checkpoints and audit trail live in the same small SQLite journal
as the autonomy session.  No raw data or storage expansion is introduced.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..consistency.checker import ConsistencyReport
from ..core.network import MechanismNetwork
from ..memory.store import MemoryStore
from ..metacognition.self_model import SelfModel
from ..resources import ResourceError, ResourceGovernor
from .agenda import ResearchAgenda, ResearchQuestion
from .autonomy import (
    ApprovalDecision, ApprovalPolicy, DenyExternalActions, ResearchJournal,
    task_id_for_question,
)
from .execution import AdapterResolver, ExperimentAdapter, ResearchExecutor


@dataclass
class SchedulerResult:
    steps: list[dict[str, Any]]
    stopped_because: str
    completed: int
    blocked: int
    needs_review: int
    cancelled: int
    recovered: int
    duration_seconds: float
    audit_events: int
    queued_remaining: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "stopped_because": self.stopped_because,
            "completed": self.completed,
            "blocked": self.blocked,
            "needs_review": self.needs_review,
            "cancelled": self.cancelled,
            "recovered": self.recovered,
            "duration_seconds": self.duration_seconds,
            "audit_events": self.audit_events,
            "queued_remaining": self.queued_remaining,
        }


class ResearchScheduler:
    """Priority queue scheduler over the research agenda."""

    _EXTERNAL_KINDS = {"gather_evidence", "test_prediction", "repair",
                       "reduce_uncertainty", "falsify_aggressively",
                       "metacognitive_gap", "quantify_mechanism",
                       "discriminate_mechanisms", "change_representation",
                       "evolve_mechanisms", "aggressively_falsify"}

    def __init__(
        self,
        network: MechanismNetwork,
        memory: MemoryStore,
        adapter: ExperimentAdapter | None,
        journal: ResearchJournal,
        governor: ResourceGovernor | None = None,
        approval: ApprovalPolicy | None = None,
        consistency: ConsistencyReport | None = None,
        rng: np.random.Generator | None = None,
        max_steps: int = 10,
        max_seconds: float = 300.0,
        stop_requested: Callable[[], bool] | None = None,
        resolver: AdapterResolver | None = None,
        evidence_max_age_seconds: float | None = None,
        max_agenda_questions: int | None = None,
    ) -> None:
        if max_steps < 0:
            raise ValueError("max_steps must be non-negative")
        if max_agenda_questions is not None and max_agenda_questions < 1:
            raise ValueError("max_agenda_questions must be positive")
        if max_seconds <= 0.0:
            raise ValueError("max_seconds must be positive")
        self.network = network
        self.memory = memory
        self.adapter = adapter
        self.resolver = resolver
        self.journal = journal
        self.governor = governor or ResourceGovernor()
        self.approval = approval or DenyExternalActions()
        self.max_steps = max_steps
        self.max_seconds = max_seconds
        self.max_agenda_questions = (max(1, max_steps)
                                     if max_agenda_questions is None
                                     else max_agenda_questions)
        self.stop_requested = stop_requested or (lambda: False)
        self.agenda = ResearchAgenda(
            network, consistency, memory=memory,
            evidence_max_age_seconds=evidence_max_age_seconds,
            self_model=SelfModel())
        self.executor = ResearchExecutor(
            network, memory, adapter, rng=rng, resolver=resolver)

    def _requires_external(self, question: ResearchQuestion) -> bool:
        if question.kind not in self._EXTERNAL_KINDS:
            return False
        if self.resolver is not None:
            return True
        return bool(getattr(self.adapter, "is_external", False))

    def _enqueue_agenda(self) -> int:
        """Enqueue up to the cap of *new* questions, skipping blocked ones.

        A blocked top question must not starve the rest of the agenda.  The
        journal refuses duplicates and blocked tasks, so the scan continues
        until the requested number of new tasks is reached or the agenda is
        exhausted.
        """
        added = 0
        for question in self.agenda.questions():
            if added >= self.max_agenda_questions:
                break
            if self.journal.enqueue(question):
                added += 1
        return added

    def _recover(self) -> int:
        recovered = 0
        for item in self.journal.queue_items({"started"}):
            question = ResearchQuestion.from_dict(item["question"])
            if self._requires_external(question):
                self.journal.mark_needs_review(
                    item["task_id"], "interrupted external action requires review")
                self.journal.record(
                    "recovery", item["task_id"], item["target"], "needs_review",
                    "interrupted external action was not retried automatically",
                    question.to_dict())
            else:
                self.journal.requeue(item["task_id"], "recovered internal task")
                self.journal.record(
                    "recovery", item["task_id"], item["target"], "requeued",
                    "interrupted internal task is safe to retry",
                    question.to_dict())
            recovered += 1
        return recovered

    def _current_question_ids(self) -> set[str]:
        return {task_id_for_question(question) for question in self.agenda.questions()}

    def _cancel_stale_queued(self) -> tuple[int, list[dict[str, Any]]]:
        """Cancel every queued question that is no longer in the agenda."""
        current = self._current_question_ids()
        cancelled: list[dict[str, Any]] = []
        for item in self.journal.queue_items({"queued"}):
            task_id = item["task_id"]
            if task_id in current:
                continue
            question = ResearchQuestion.from_dict(item["question"])
            self.journal.set_queue_state(
                task_id, "cancelled", "question is no longer in the agenda")
            self.journal.record(
                "queue", task_id, question.target, "cancelled",
                "question is no longer in the agenda", question.to_dict())
            cancelled.append({
                "task_id": task_id, "kind": question.kind,
                "target": question.target})
        if len(cancelled) <= 1:
            steps = [{**item, "status": "cancelled",
                      "summary": "question is no longer in the agenda"}
                     for item in cancelled]
        elif cancelled:
            steps = [{
                "task_id": "queue_hygiene", "kind": "queue", "target": None,
                "status": "cancelled",
                "summary": f"cancelled {len(cancelled)} stale queued question(s)"}]
        else:
            steps = []
        return len(cancelled), steps

    def run(self, max_steps: int | None = None,
            max_seconds: float | None = None) -> SchedulerResult:
        limit = self.max_steps if max_steps is None else max_steps
        duration_limit = self.max_seconds if max_seconds is None else max_seconds
        if limit < 0:
            raise ValueError("max_steps must be non-negative")
        if duration_limit <= 0.0:
            raise ValueError("max_seconds must be positive")
        started_at = time.monotonic()
        recovered = self._recover()
        cancelled, stale_steps = self._cancel_stale_queued()
        steps: list[dict[str, Any]] = list(stale_steps)
        completed = blocked = needs_review = 0
        reason = "max_steps"
        for _ in range(limit):
            if self.stop_requested():
                reason = "kill_switch"
                break
            if time.monotonic() - started_at >= duration_limit:
                reason = "time_budget"
                break
            try:
                self.memory.enforce_budget(self.governor)
            except ResourceError as exc:
                self.journal.record("resource", None, None, "blocked", str(exc))
                reason = "resource_budget"
                break
            self._enqueue_agenda()
            item = self.journal.next_queued()
            if item is None:
                reason = "no_queued_tasks"
                break
            task_id = item["task_id"]
            question = ResearchQuestion.from_dict(item["question"])
            if task_id not in self._current_question_ids():
                self.journal.set_queue_state(
                    task_id, "cancelled", "question is no longer in the agenda")
                self.journal.record("queue", task_id, question.target, "cancelled",
                                    "question is no longer in the agenda",
                                    question.to_dict())
                steps.append({"task_id": task_id, "kind": question.kind,
                              "target": question.target, "status": "cancelled",
                              "summary": "question is no longer in the agenda"})
                cancelled += 1
                continue
            effective = self.executor.adapter_for(question)
            if effective is None:
                decision = ApprovalDecision(True, "no adapter selected")
            else:
                decision = self.approval.decide(question, effective)
            self.journal.record(
                "approval", task_id, question.target,
                "approved" if decision.approved else "denied",
                decision.reason, question.to_dict())
            step = {"task_id": task_id, "kind": question.kind,
                    "target": question.target, "rationale": question.rationale,
                    "approved": decision.approved,
                    "approval_reason": decision.reason}
            if not decision.approved:
                self.journal.mark_blocked(task_id, decision.reason)
                step.update({"status": "blocked", "summary": decision.reason})
                steps.append(step)
                blocked += 1
                continue
            try:
                self.governor.charge_branch(question.target, steps=1)
            except ResourceError as exc:
                self.journal.record("resource", task_id, question.target,
                                    "blocked", str(exc), question.to_dict())
                self.journal.mark_blocked(task_id, str(exc))
                step.update({"status": "blocked", "summary": str(exc)})
                steps.append(step)
                blocked += 1
                continue
            self.executor.adapter = effective
            self.journal.mark_started(task_id, "execution started")
            self.journal.record("task_start", task_id, question.target,
                                "started", "execution started", question.to_dict())
            step_started = time.monotonic()
            try:
                outcome = self.executor.execute(question)
            except Exception as exc:  # an interrupted external action must be reviewed
                self._record_branch_time(task_id, question, step_started)
                detail = f"task raised {type(exc).__name__}: {exc}"
                self.journal.mark_needs_review(task_id, detail)
                self.journal.record("task_error", task_id, question.target,
                                    "needs_review", detail, question.to_dict())
                step.update({"status": "needs_review", "summary": detail})
                steps.append(step)
                needs_review += 1
                continue
            self._record_branch_time(task_id, question, step_started)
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
                self.journal.mark_blocked(task_id, outcome.summary)
                blocked += 1
        else:
            reason = "max_steps"
        duration = time.monotonic() - started_at
        return SchedulerResult(
            steps=steps,
            stopped_because=reason,
            completed=completed,
            blocked=blocked,
            needs_review=needs_review,
            cancelled=cancelled,
            recovered=recovered,
            duration_seconds=float(duration),
            audit_events=self.journal.stats()["events"],
            queued_remaining=len(self.journal.queue_items({"queued"})),
        )

    def _record_branch_time(self, task_id: str,
                            question: ResearchQuestion,
                            started: float) -> None:
        elapsed = max(0.0, time.monotonic() - started)
        if not self.governor.record_branch_cost(question.target, elapsed):
            self.journal.record(
                "resource", task_id, question.target, "exhausted",
                f"research branch time budget exhausted after {elapsed:.3f}s",
                question.to_dict())

    def pending_reviews(self) -> list[dict[str, Any]]:
        return self.journal.queue_items({"needs_review"})

    def resolve_review(self, task_id: str, approve: bool,
                       detail: str = "") -> None:
        self.journal.resolve_review(task_id, approve, detail)
        self.journal.record(
            "review", task_id, None,
            "requeued" if approve else "blocked",
            detail or ("approved after review" if approve else "rejected after review"))

    def retry(self, task_id: str, detail: str = "") -> None:
        self.journal.requeue(task_id, detail or "explicit retry")
        self.journal.record("queue", task_id, None, "requeued",
                            detail or "explicit retry")
