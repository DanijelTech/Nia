"""Long-running supervisor for the persistent research scheduler.

The supervisor runs scheduler cycles until a deadline, a stop switch or a
cycle cap.  A failed cycle is recorded and the next cycle continues; the mean
time to recovery (MTTR) is measured from the failure to the next successful
cycle.  The supervisor itself never fabricates a question: it only refreshes
sources and delegates to the deterministic scheduler.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from ..metacognition.growth import understanding_snapshot
from .autonomy import ResearchJournal
from .scheduler import ResearchScheduler

logger = logging.getLogger(__name__)


@dataclass
class SupervisorReport:
    cycles: int
    completed: int
    blocked: int
    needs_review: int
    cancelled: int
    recovered: int
    errors: int
    recoveries: int
    uptime_seconds: float
    mttr_seconds: float | None
    stopped_because: str
    started_at: str
    finished_at: str
    cycle_reports: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycles": self.cycles,
            "completed": self.completed,
            "blocked": self.blocked,
            "needs_review": self.needs_review,
            "cancelled": self.cancelled,
            "recovered": self.recovered,
            "errors": self.errors,
            "recoveries": self.recoveries,
            "uptime_seconds": self.uptime_seconds,
            "mttr_seconds": self.mttr_seconds,
            "stopped_because": self.stopped_because,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "cycle_reports": self.cycle_reports,
        }


class Supervisor:
    """Run scheduler cycles with restart, audit and MTTR measurement."""

    def __init__(
        self,
        scheduler: ResearchScheduler,
        journal: ResearchJournal,
        refresher: Callable[[], None] | None = None,
        stop_requested: Callable[[], bool] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        cycle_seconds: float = 3600.0,
        idle_seconds: float = 1.0,
        max_cycles: int | None = None,
        max_seconds: float | None = None,
        max_steps_per_cycle: int | None = None,
        max_seconds_per_cycle: float | None = None,
        observer: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        if cycle_seconds < 0.0:
            raise ValueError("cycle_seconds must be non-negative")
        if idle_seconds < 0.0:
            raise ValueError("idle_seconds must be non-negative")
        if max_cycles is None and max_seconds is None:
            raise ValueError("supervisor needs max_cycles or max_seconds")
        if max_cycles is not None and max_cycles < 0:
            raise ValueError("max_cycles must be non-negative")
        if max_seconds is not None and max_seconds <= 0.0:
            raise ValueError("max_seconds must be positive")
        if max_steps_per_cycle is not None and max_steps_per_cycle < 0:
            raise ValueError("max_steps_per_cycle must be non-negative")
        if max_seconds_per_cycle is not None and max_seconds_per_cycle <= 0.0:
            raise ValueError("max_seconds_per_cycle must be positive")
        self.scheduler = scheduler
        self.journal = journal
        self.refresher = refresher
        self.stop_requested = stop_requested or (lambda: False)
        self.sleep = sleep
        self.clock = clock
        self.cycle_seconds = cycle_seconds
        self.idle_seconds = idle_seconds
        self.max_cycles = max_cycles
        self.max_seconds = max_seconds
        self.max_steps_per_cycle = max_steps_per_cycle
        self.max_seconds_per_cycle = max_seconds_per_cycle
        self.observer = observer

    def _notify(self, event: str, payload: dict[str, Any]) -> None:
        if self.observer is None:
            return
        try:
            self.observer(event, payload)
        except Exception as exc:  # a broken observer must not stop research
            logger.error("observer failed on %s: %s", event, exc)

    def run(self) -> SupervisorReport:
        started_at = datetime.now(timezone.utc).isoformat()
        start = self.clock()
        cycles = completed = blocked = needs_review = cancelled = recovered = 0
        errors = recoveries = 0
        recovery_times: list[float] = []
        last_error_at: float | None = None
        cycle_reports: list[dict[str, Any]] = []
        reason = "max_cycles" if self.max_cycles is not None else "time_budget"
        logger.info(
            "supervisor start: max_cycles=%s max_seconds=%s cycle_seconds=%s",
            self.max_cycles, self.max_seconds, self.cycle_seconds)
        self._notify("supervisor_start", {
            "max_cycles": self.max_cycles,
            "max_seconds": self.max_seconds,
            "cycle_seconds": self.cycle_seconds,
            "idle_seconds": self.idle_seconds,
        })

        while True:
            if self.stop_requested():
                reason = "kill_switch"
                break
            if self.max_cycles is not None and cycles >= self.max_cycles:
                reason = "max_cycles"
                break
            if (self.max_seconds is not None
                    and self.clock() - start >= self.max_seconds):
                reason = "time_budget"
                break
            had_steps = False
            self._notify("cycle_start", {"cycle": cycles + 1})
            try:
                if self.refresher is not None:
                    self.refresher()
                result = self.scheduler.run(
                    max_steps=self.max_steps_per_cycle,
                    max_seconds=self.max_seconds_per_cycle)
            except Exception as exc:
                errors += 1
                cycles += 1
                last_error_at = self.clock()
                detail = f"{type(exc).__name__}: {exc}"
                self.journal.record(
                    "supervisor_error", None, None, "error", detail, {})
                cycle_reports.append(
                    {"cycle": cycles, "status": "error", "error": detail})
                self._notify("cycle_error", {
                    "cycle": cycles, "error": detail})
                logger.error("cycle %d failed: %s", cycles, detail)
            else:
                cycles += 1
                had_steps = bool(result.steps)
                completed += result.completed
                blocked += result.blocked
                needs_review += result.needs_review
                cancelled += result.cancelled
                recovered += result.recovered
                if last_error_at is not None:
                    recovery_times.append(self.clock() - last_error_at)
                    recoveries += 1
                    last_error_at = None
                self.journal.record(
                    "supervisor_cycle", None, None, "completed",
                    f"cycle {cycles}", result.to_dict())
                cycle_reports.append(
                    {"cycle": cycles, "status": "completed",
                     "scheduler": result.to_dict()})
                logger.info(
                    "cycle %d completed: completed=%d blocked=%d "
                    "needs_review=%d cancelled=%d recovered=%d queued=%d",
                    cycles, result.completed, result.blocked,
                    result.needs_review, result.cancelled, result.recovered,
                    result.queued_remaining)
                if result.steps:
                    for index, step in enumerate(result.steps, 1):
                        self._notify("step", dict(step))
                        evidence = (f" | evidence={step['evidence_id']}"
                                    if step.get("evidence_id") else "")
                        logger.info(
                            "  step %d: %s -> %s: %s (%s) | %s%s",
                            index, step.get("kind", "?"),
                            step.get("target", "?"), step.get("status", "?"),
                            "approved" if step.get("approved", True)
                            else "denied",
                            step.get("summary", ""), evidence)
                        logger.debug("    rationale: %s",
                                     step.get("rationale", ""))
                        if step.get("outcome") is not None:
                            logger.debug("    outcome: %s", step["outcome"])
                else:
                    logger.info("  no steps executed (queue empty)")
                network = getattr(self.scheduler, "network", None)
                memory = getattr(self.scheduler, "memory", None)
                if memory is not None:
                    snapshot = understanding_snapshot(network, memory)
                    self._notify("understanding", snapshot.to_dict())
                    mean = snapshot.mean_parameter_relative_uncertainty
                    logger.info(
                        "understanding: mechanisms=%d understood=%d "
                        "not_understood=%d refuted_mechanisms=%d evidence=%d "
                        "predictions=%d supported=%d refuted=%d untested=%d "
                        "inconclusive=%d mean_rel_uncertainty=%s",
                        snapshot.mechanisms, snapshot.mechanisms_understood,
                        snapshot.mechanisms_not_understood,
                        snapshot.mechanisms_refuted,
                        snapshot.evidence_items,
                        snapshot.predictions, snapshot.supported_predictions,
                        snapshot.refuted_predictions,
                        snapshot.untested_predictions,
                        snapshot.inconclusive_predictions,
                        "n/a" if mean is None else f"{mean:.3g}")
                self._notify("cycle_end", {
                    "cycle": cycles, "status": "completed",
                    "scheduler": result.to_dict()})

            if self.max_cycles is not None and cycles >= self.max_cycles:
                reason = "max_cycles"
                break
            if (self.max_seconds is not None
                    and self.clock() - start >= self.max_seconds):
                reason = "time_budget"
                break
            if self.stop_requested():
                reason = "kill_switch"
                break
            wait = self.cycle_seconds
            if not had_steps:
                wait = max(wait, self.idle_seconds)
            if wait > 0.0:
                self.sleep(wait)

        uptime = self.clock() - start
        mttr = (sum(recovery_times) / len(recovery_times)
                if recovery_times else None)
        report = SupervisorReport(
            cycles=cycles, completed=completed, blocked=blocked,
            needs_review=needs_review, cancelled=cancelled,
            recovered=recovered, errors=errors, recoveries=recoveries,
            uptime_seconds=uptime, mttr_seconds=mttr,
            stopped_because=reason, started_at=started_at,
            finished_at=datetime.now(timezone.utc).isoformat(),
            cycle_reports=cycle_reports)
        self.journal.record(
            "supervisor_stop", None, None, reason, f"stopped: {reason}",
            report.to_dict())
        logger.info(
            "supervisor stop: %s uptime=%.1fs cycles=%d completed=%d "
            "blocked=%d errors=%d recoveries=%d mttr=%s",
            reason, uptime, cycles, completed, blocked, errors, recoveries,
            mttr)
        self._notify("supervisor_stop", report.to_dict())
        return report
