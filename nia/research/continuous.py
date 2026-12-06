"""Continuous autonomous research orchestration.

The researcher wraps the bounded ``Supervisor`` with a verbose journal, a
metacognitive assessment on every cycle and every step, a self model of known
gaps, bounded forgetting and an explicit next-question record.  It does not
duplicate the scheduler: the scheduler still chooses and executes questions,
the supervisor still owns cycles, restarts and MTTR, and this class makes the
process observable and metacognitively explicit.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from ..logging import VerboseJournal
from ..memory.store import ForgettingPolicy, MemoryStore
from ..metacognition.self_model import SelfModel
from ..metacognition.understanding_assessment import assess as assess_understanding
from ..resources import ResourceError, ResourceGovernor
from .autonomy import ResearchJournal
from .scheduler import ResearchScheduler
from .supervisor import Supervisor

if TYPE_CHECKING:
    from ..observation import ObservationBatch


@dataclass(frozen=True)
class ContinuousReport:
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
    understanding: dict[str, Any]
    verbose_records: int
    observation_findings: int
    web_pages: int
    web_claims: int
    supervisor: dict[str, Any]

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
            "understanding": dict(self.understanding),
            "verbose_records": self.verbose_records,
            "observation_findings": self.observation_findings,
            "web_pages": self.web_pages,
            "web_claims": self.web_claims,
            "supervisor": dict(self.supervisor),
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
        refresher: Callable[[], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        cycle_seconds: float = 0.0,
        idle_seconds: float = 30.0,
        max_cycles: int | None = None,
        max_seconds: float | None = None,
        max_steps_per_cycle: int | None = None,
        max_seconds_per_cycle: float | None = None,
        forget_every_cycles: int = 1,
        forgetting_policy: ForgettingPolicy | None = None,
        working_capacity: int | None = None,
        observation: Callable[[], "ObservationBatch"] | None = None,
        observe_every_cycles: int = 0,
        web_observation: Callable[[], Any] | None = None,
        web_observe_every_cycles: int = 0,
        aggressive_falsification: Callable[[], dict[str, Any] | None] | None = None,
    ) -> None:
        if forget_every_cycles < 0:
            raise ValueError("forget_every_cycles must be non-negative")
        if observe_every_cycles < 0:
            raise ValueError("observe_every_cycles must be non-negative")
        if observe_every_cycles > 0 and observation is None:
            raise ValueError(
                "observe_every_cycles needs an observation callback")
        if web_observe_every_cycles < 0:
            raise ValueError("web_observe_every_cycles must be non-negative")
        if web_observe_every_cycles > 0 and web_observation is None:
            raise ValueError(
                "web_observe_every_cycles needs a web observation callback")
        if working_capacity is not None and working_capacity < 0:
            raise ValueError("working_capacity must be non-negative")
        self.scheduler = scheduler
        self.journal = journal
        self.verbose = verbose
        self.governor = governor
        self.forget_every_cycles = forget_every_cycles
        self.forgetting_policy = forgetting_policy or ForgettingPolicy()
        self.working_capacity = working_capacity
        self.observation = observation
        self.observe_every_cycles = observe_every_cycles
        self.web_observation = web_observation
        self.web_observe_every_cycles = web_observe_every_cycles
        self._cycles_since_web = 0
        self._web_pages = 0
        self._web_claims = 0
        self._aggressive_falsification = aggressive_falsification
        self._cycle_had_falsification = False
        self._cycles_since_observation = 0
        self._observation_findings = 0
        self._cycles_since_forget = 0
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
        self._cycle = 0
        self._network_snapshot = self._snapshot_network()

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
            scheduler, journal, refresher=refresher, stop_requested=stop,
            sleep=sleep, clock=clock,
            cycle_seconds=cycle_seconds, idle_seconds=idle_seconds,
            max_cycles=max_cycles, max_seconds=max_seconds,
            max_steps_per_cycle=max_steps_per_cycle,
            max_seconds_per_cycle=max_seconds_per_cycle,
            observer=self._observe)

    def _snapshot_network(self) -> dict[str, tuple[int, str, int, str]]:
        network = getattr(self.scheduler, "network", None)
        if network is None:
            return {}
        return {
            mechanism.id: (mechanism.revision, mechanism.status,
                           mechanism.complexity(), mechanism.description)
            for mechanism in network.all()
        }

    def _log_network_changes(self) -> None:
        current = self._snapshot_network()
        before = self._network_snapshot
        for mechanism_id in sorted(set(before) | set(current)):
            if mechanism_id not in before:
                detail = f"revision {current[mechanism_id][0]}"
                self.verbose.network_update(
                    mechanism_id, "registered", detail)
                self.journal.record("network", None, mechanism_id,
                                    "registered", detail)
            elif mechanism_id not in current:
                self.verbose.network_update(
                    mechanism_id, "removed", "no longer in the network")
                self.journal.record("network", None, mechanism_id,
                                    "removed", "no longer in the network")
            else:
                old = before[mechanism_id]
                new = current[mechanism_id]
                if old[0] != new[0]:
                    detail = f"{old[0]} -> {new[0]}"
                    self.verbose.network_update(
                        mechanism_id, "revision", detail)
                    self.journal.record("network", None, mechanism_id,
                                        "revision", detail)
                if old[1] != new[1]:
                    detail = f"{old[1]} -> {new[1]}"
                    self.verbose.network_update(
                        mechanism_id, "status", detail)
                    self.journal.record("network", None, mechanism_id,
                                        "status", detail)
                if old[2] != new[2]:
                    detail = f"{old[2]} -> {new[2]}"
                    self.verbose.network_update(
                        mechanism_id, "complexity", detail)
                    self.journal.record("network", None, mechanism_id,
                                        "complexity", detail)
        self._network_snapshot = current

    def _log_cycle_plan(self) -> None:
        agenda = getattr(self.scheduler, "agenda", None)
        if agenda is None:
            return
        question = agenda.next_question()
        if question is None:
            self.verbose.record(
                "question", "cycle_plan", None,
                "no research question remains in the current agenda")
            return
        self.verbose.question(question)
        self.journal.record(
            "question", None, question.target, "planned",
            question.rationale, question.to_dict())

    def _audit_hierarchy(self) -> None:
        network = getattr(self.scheduler, "network", None)
        if network is None:
            return
        try:
            hierarchy = network.build_hierarchy()
            consistency = network.detect_inconsistencies_across_levels()
        except Exception as exc:
            self.verbose.record(
                "hierarchy", "error", None,
                f"hierarchy audit failed: {exc}", error=str(exc))
            return
        self.verbose.record(
            "hierarchy", "audit", None,
            f"levels={len(hierarchy.levels)} roots={len(hierarchy.roots)} "
            f"leaves={len(hierarchy.leaves)} "
            f"consistent={consistency.is_consistent}",
            hierarchy=hierarchy.to_dict(),
            consistency=consistency.to_dict())
        self.journal.record(
            "hierarchy", None, None,
            "consistent" if consistency.is_consistent else "inconsistent",
            f"levels={len(hierarchy.levels)} checked={consistency.checked_outputs}",
            consistency.to_dict())

    def _observe(self, event: str, payload: dict[str, Any]) -> None:
        self._records += 1
        if event == "supervisor_start":
            self.verbose.record(
                "supervisor", "start", None, "continuous research started",
                **payload)
        elif event == "cycle_start":
            self._cycle = int(payload["cycle"])
            self._cycle_had_falsification = False
            self.verbose.start_cycle(self._cycle)
            self.verbose.record(
                "cycle", "start", None,
                f"cycle {self._cycle} started", **payload)
            assessment = self._assessment()
            self._last_understanding = dict(assessment)
            self.verbose.record(
                "metacognition", "assessment", None,
                f"support_score={assessment.get('support_score')} "
                f"understood={assessment.get('mechanisms_understood')} "
                f"not_understood={assessment.get('mechanisms_not_understood')} "
                f"prediction_only={assessment.get('prediction_only')}",
                assessment=assessment)
            gaps = self._self_model()
            if gaps:
                self.verbose.record(
                    "metacognition", "gap", None,
                    f"{len(gaps)} known gap(s) before this cycle",
                    gaps=list(gaps))
            self._log_cycle_plan()
            self._audit_hierarchy()
        elif event == "step":
            if payload.get("kind") == "falsify_aggressively":
                self._cycle_had_falsification = True
            self.verbose.step(payload)
            self._log_step_metacognition(payload)
            self._log_step_hypotheses(payload)
            self._log_network_changes()
        elif event == "understanding":
            self._last_understanding = dict(payload)
            self.verbose.understanding(payload)
        elif event == "cycle_end":
            self.verbose.record(
                "cycle", "end", None,
                f"cycle {payload.get('cycle')} {payload.get('status')}",
                **payload)
            self._maybe_forget()
            self._maybe_observe()
            self._maybe_web_observe()
            self._maybe_aggressive_falsification()
            self._log_next_question()
        elif event == "cycle_error":
            self.verbose.record(
                "cycle", "error", None,
                f"cycle {payload.get('cycle')} failed: {payload.get('error')}",
                **payload)
        elif event == "supervisor_stop":
            self.verbose.record(
                "supervisor", "stop", None,
                f"stopped: {payload.get('stopped_because')}", **payload)

    def _log_step_metacognition(self, step: dict[str, Any]) -> None:
        assessment = self._assessment()
        self._last_understanding = dict(assessment)
        target = step.get("target")
        self.verbose.record(
            "metacognition", "step", target,
            f"after {step.get('kind')} ({step.get('status')}): "
            f"support_score={assessment.get('support_score')} "
            f"understood={assessment.get('mechanisms_understood')} "
            f"not_understood={assessment.get('mechanisms_not_understood')} "
            f"prediction_only={assessment.get('prediction_only')}",
            assessment=assessment,
            step_kind=step.get("kind"),
            step_status=step.get("status"))

    def _log_step_hypotheses(self, step: dict[str, Any]) -> None:
        target = str(step.get("target") or "")
        outcome = step.get("outcome")
        if not isinstance(outcome, dict):
            return
        details = outcome.get("details")
        if not isinstance(details, dict):
            return
        hypotheses = details.get("hypotheses")
        if isinstance(hypotheses, list) and hypotheses:
            self.verbose.hypotheses(
                [entry for entry in hypotheses if isinstance(entry, dict)])
        rejected = details.get("rejected")
        if isinstance(rejected, list):
            for entry in rejected:
                if isinstance(entry, dict):
                    self.verbose.rejection(
                        "hypothesis", target,
                        str(entry.get("reason", "rejected by model selection")))
        audit = details.get("structural_audit")
        if isinstance(audit, dict):
            plan = audit.get("plan")
            if isinstance(plan, dict):
                for condition in plan.get("conditions", [])[:20]:
                    if isinstance(condition, dict):
                        self.verbose.record(
                            "falsification", "probe", target,
                            str(condition.get("description", "")),
                            condition=condition)
            for outcome_entry in audit.get("outcomes", [])[:20]:
                if isinstance(outcome_entry, dict):
                    self.verbose.record(
                        "falsification", "outcome", target,
                        str(outcome_entry.get("detail", "")),
                        outcome=outcome_entry)

    def _forgetting_pressure(self, memory: MemoryStore) -> str:
        if self.governor is None:
            return ""
        size = memory.disk_bytes()
        budget = self.governor.budget
        if size >= 0.8 * budget.disk_bytes:
            return f"disk {size}/{budget.disk_bytes} bytes"
        usage = self.governor.usage()
        if usage["ram_bytes"] >= 0.8 * budget.ram_bytes:
            return f"ram {usage['ram_bytes']}/{budget.ram_bytes} bytes"
        return ""

    def _maybe_forget(self) -> None:
        memory = getattr(self.scheduler, "memory", None)
        if not isinstance(memory, MemoryStore):
            return
        pressure = self._forgetting_pressure(memory)
        if pressure:
            self.verbose.record(
                "memory", "pressure", None,
                f"forgetting triggered by resource pressure: {pressure}",
                pressure=pressure)
        elif self.forget_every_cycles == 0:
            return
        else:
            self._cycles_since_forget += 1
            if self._cycles_since_forget < self.forget_every_cycles:
                return
        self._cycles_since_forget = 0
        try:
            if self.working_capacity is not None:
                memory.enforce_working_capacity(self.working_capacity)
            report = memory.summarize_and_forget(self.forgetting_policy)
        except Exception as exc:  # forgetting must not stop research
            self.verbose.record(
                "memory", "forget_error", None,
                f"forgetting failed: {exc}", error=str(exc))
            return
        payload = report.to_dict()
        self.verbose.record(
            "memory", "forget", None,
            f"forgetting removed {len(report.removed)} item(s) and kept "
            f"{len(report.kept)}; freed {payload['bytes_freed']} byte(s)",
            report=payload)

    def _maybe_observe(self) -> None:
        if self.observe_every_cycles == 0 or self.observation is None:
            return
        self._cycles_since_observation += 1
        if self._cycles_since_observation < self.observe_every_cycles:
            return
        self._cycles_since_observation = 0
        try:
            batch = self.observation()
        except Exception as exc:  # observation must not stop research
            self.verbose.record(
                "observation", "error", None,
                f"observation failed: {exc}", error=str(exc))
            return
        for error in batch.errors:
            self.verbose.record(
                "observation", "error", error.get("source"),
                str(error.get("error", "observation source failed")),
                error=dict(error))
        for report in batch.reports:
            self.verbose.record(
                "observation", "report", report.source.name,
                f"observed {report.rows_observed} row(s) and archived "
                f"{report.rows_archived}",
                source=report.source.to_dict(),
                rows_observed=report.rows_observed,
                rows_archived=report.rows_archived)
            for finding in report.findings:
                self._observation_findings += 1
                self.verbose.record(
                    "observation", finding.kind,
                    finding.mechanism_id or report.source.name,
                    finding.summary, finding=finding.to_dict())
        for question in batch.questions:
            self.verbose.record(
                "question", "observation", question.target,
                question.rationale, question=question.to_dict())

    def _maybe_web_observe(self) -> None:
        if self.web_observe_every_cycles == 0 or self.web_observation is None:
            return
        self._cycles_since_web += 1
        if self._cycles_since_web < self.web_observe_every_cycles:
            return
        self._cycles_since_web = 0
        try:
            report = self.web_observation()
        except Exception as exc:
            self.verbose.record(
                "web", "error", None,
                f"web observation failed: {exc}", error=str(exc))
            return
        for error in getattr(report, "errors", []):
            self.verbose.record(
                "web", "error", error.get("url"),
                str(error.get("error", "web fetch failed")), error=dict(error))
        pages = getattr(report, "pages", [])
        claims = getattr(report, "claims", [])
        self._web_pages += len(pages)
        self._web_claims += len(claims)
        for page in pages:
            self.verbose.record(
                "web", "page", page.url,
                f"{page.title[:120]} | {len(page.links)} link(s)",
                page=page.to_dict())
        skipped = int(getattr(report, "skipped_cached", 0))
        self.verbose.record(
            "web", "report", None,
            f"observed {len(pages)} web page(s), {len(claims)} claim(s), "
            f"skipped {skipped} cached page(s)",
            pages=len(pages), claims=len(claims),
            skipped_cached=skipped,
            errors=len(getattr(report, "errors", [])))
        self.journal.record(
            "web", None, None, "observed",
            f"pages={len(pages)} claims={len(claims)} "
            f"skipped={skipped} errors={len(getattr(report, 'errors', []))}")

    def _maybe_aggressive_falsification(self) -> None:
        if self._aggressive_falsification is None:
            return
        if self._cycle_had_falsification:
            self.verbose.record(
                "falsification", "aggressive_skipped", None,
                "aggressive falsification already ran in this cycle")
            return
        try:
            payload = self._aggressive_falsification()
        except Exception as exc:
            self.verbose.record(
                "falsification", "aggressive_error", None,
                f"aggressive falsification failed: {exc}", error=str(exc))
            return
        if payload is None:
            self.verbose.record(
                "falsification", "aggressive_none", None,
                "no mechanism was eligible for aggressive falsification")
            return
        target = payload.get("question", {}).get("target")
        status = payload.get("status", "?")
        self.verbose.record(
            "falsification", "aggressive", target,
            f"aggressive falsification {status}: {payload.get('summary', '')}",
            outcome=payload)
        self.journal.record(
            "falsification", None, target, status,
            str(payload.get("summary", "")), payload)
        self._log_network_changes()

    def _log_next_question(self) -> None:
        agenda = getattr(self.scheduler, "agenda", None)
        if agenda is None:
            return
        question = agenda.next_question()
        if question is None:
            self.verbose.record(
                "next_question", "none", None,
                "no research question remains in the current agenda")
            return
        self.verbose.next_question(question)

    def run(self) -> ContinuousReport:
        report = self.supervisor.run()
        return ContinuousReport(
            cycles=report.cycles,
            completed=report.completed,
            blocked=report.blocked,
            needs_review=report.needs_review,
            cancelled=report.cancelled,
            recovered=report.recovered,
            errors=report.errors,
            recoveries=report.recoveries,
            uptime_seconds=report.uptime_seconds,
            mttr_seconds=report.mttr_seconds,
            stopped_because=report.stopped_because,
            understanding=dict(self._last_understanding),
            verbose_records=self._records,
            observation_findings=self._observation_findings,
            web_pages=self._web_pages,
            web_claims=self._web_claims,
            supervisor=report.to_dict(),
        )
