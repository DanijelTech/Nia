"""Continuous autonomous research orchestration.

The researcher wraps the bounded ``Supervisor`` with a verbose journal and an
optional metacognitive assessment.  It does not duplicate the scheduler: the
scheduler still chooses and executes questions, the supervisor still owns
cycles, restarts and MTTR, and this class makes the process observable and
metacognitively explicit.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

from ..logging import VerboseJournal
from ..metacognition.self_model import SelfModel
from ..metacognition.understanding_assessment import assess as assess_understanding
from ..resources import ResourceError, ResourceGovernor
from .autonomy import ResearchJournal
from .scheduler import ResearchScheduler
from .supervisor import Supervisor


@dataclass(frozen=True)
class ContinuousReport:
    cycles: int
    completed: int
    blocked: int
    errors: int
    stopped_because: str
    uptime_seconds: float
    understanding: dict[str, Any]
    verbose_records: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycles": self.cycles,
            "completed": self.completed,
            "blocked": self.blocked,
            "errors": self.errors,
            "stopped_because": self.stopped_because,
            "uptime_seconds": self.uptime_seconds,
            "understanding": dict(self.understanding),
            "verbose_records": self.verbose_records,
        }


class ContinuousResearcher:
    """Run scheduler cycles indefinitely with explicit metacognitive logging."""

    def __init__(
        self,
        scheduler: ResearchScheduler,
        journal: ResearchJournal,
        verbose: VerboseJournal,
        *,
        assessment: Callable[[], dict[str, Any]] | None = None,
        self_model: Callable[[], list[dict[str, Any]]] | None = None,
        governor: ResourceGovernor | None = None,
        stop_requested: Callable[[], bool] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        cycle_seconds: float = 0.0,
        idle_seconds: float = 30.0,
        max_cycles: int | None = None,
        max_seconds: float | None = None,
        max_steps_per_cycle: int | None = None,
        max_seconds_per_cycle: float | None = None,
    ) -> None:
        self.verbose = verbose
        self.governor = governor
        self._assessment = assessment or (
            lambda: assess_understanding(
                scheduler.network, scheduler.memory).to_dict())
        model = SelfModel()

        def default_self_model() -> list[dict[str, Any]]:
            model.update(scheduler.network, scheduler.memory, journal,
                         governor)
            return model.gaps()

        self._self_model = self_model or default_self_model
        self._last_understanding: dict[str, Any] = {}
        self._records = 0

        def stop() -> bool:
            if stop_requested is not None and stop_requested():
                return True
            if governor is not None:
                try:
                    governor.check()
                except ResourceError:
                    return True
            return False

        self.supervisor = Supervisor(
            scheduler, journal, stop_requested=stop, sleep=sleep, clock=clock,
            cycle_seconds=cycle_seconds, idle_seconds=idle_seconds,
            max_cycles=max_cycles, max_seconds=max_seconds,
            max_steps_per_cycle=max_steps_per_cycle,
            max_seconds_per_cycle=max_seconds_per_cycle,
            observer=self._observe)

    def _observe(self, event: str, payload: dict[str, Any]) -> None:
        self._records += 1
        if event == "supervisor_start":
            self.verbose.record(
                "supervisor", "start", None, "continuous research started",
                **payload)
        elif event == "cycle_start":
            cycle = int(payload["cycle"])
            self.verbose.start_cycle(cycle)
            self.verbose.record(
                "cycle", "start", None, f"cycle {cycle} started", cycle=cycle)
            assessment = self._assessment()
            self._last_understanding = dict(assessment)
            self.verbose.record(
                "metacognition", "assessment", None,
                f"understanding_score={assessment.get('understanding_score')} "
                f"prediction_only={assessment.get('prediction_only')}",
                assessment=assessment)
            gaps = self._self_model()
            if gaps:
                self.verbose.record(
                    "metacognition", "gap", None,
                    f"{len(gaps)} known gap(s) before this cycle",
                    gaps=list(gaps))
        elif event == "step":
            self.verbose.step(payload)
        elif event == "understanding":
            self._last_understanding = dict(payload)
            self.verbose.understanding(payload)
        elif event == "cycle_end":
            self.verbose.record(
                "cycle", "end", None,
                f"cycle {payload.get('cycle')} {payload.get('status')}",
                **payload)
        elif event == "cycle_error":
            self.verbose.record(
                "cycle", "error", None,
                f"cycle {payload.get('cycle')} failed: {payload.get('error')}",
                **payload)
        elif event == "supervisor_stop":
            self.verbose.record(
                "supervisor", "stop", None,
                f"stopped: {payload.get('stopped_because')}", **payload)

    def run(self) -> ContinuousReport:
        report = self.supervisor.run()
        return ContinuousReport(
            cycles=report.cycles,
            completed=report.completed,
            blocked=report.blocked,
            errors=report.errors,
            stopped_because=report.stopped_because,
            uptime_seconds=report.uptime_seconds,
            understanding=dict(self._last_understanding),
            verbose_records=self._records,
        )
