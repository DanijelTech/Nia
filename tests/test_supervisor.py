import logging

import pytest

from nia.research.autonomy import ResearchJournal
from nia.research.scheduler import SchedulerResult
from nia.research.supervisor import Supervisor
from nia.supervise import _stop_file_guard, parse_duration


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class FakeScheduler:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    def run(self, max_steps: int | None = None,
            max_seconds: float | None = None) -> SchedulerResult:
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, SchedulerResult)
        return outcome


def _result(completed: int = 0, blocked: int = 0) -> SchedulerResult:
    return SchedulerResult(
        steps=[], stopped_because="max_steps", completed=completed,
        blocked=blocked, needs_review=0, cancelled=0, recovered=0,
        duration_seconds=0.0, audit_events=0, queued_remaining=0)


def test_supervisor_runs_cycles_and_stops_at_max_cycles():
    clock = FakeClock()
    journal = ResearchJournal(":memory:")
    scheduler = FakeScheduler([_result(1), _result(2), _result(3)])
    supervisor = Supervisor(
        scheduler, journal, clock=clock, sleep=clock.sleep,
        cycle_seconds=10.0, max_cycles=3)
    report = supervisor.run()
    assert report.cycles == 3
    assert report.completed == 6
    assert report.uptime_seconds == 20.0
    assert report.stopped_because == "max_cycles"
    assert scheduler.calls == 3


def test_supervisor_measures_mttr_after_an_error():
    clock = FakeClock()
    journal = ResearchJournal(":memory:")
    scheduler = FakeScheduler([RuntimeError("boom"), _result(1)])
    supervisor = Supervisor(
        scheduler, journal, clock=clock, sleep=clock.sleep,
        cycle_seconds=10.0, max_cycles=2)
    report = supervisor.run()
    assert report.errors == 1
    assert report.recoveries == 1
    assert report.mttr_seconds == 10.0
    assert report.completed == 1


def test_supervisor_honours_the_stop_switch():
    clock = FakeClock()
    journal = ResearchJournal(":memory:")
    scheduler = FakeScheduler([_result(1), _result(1), _result(1)])
    supervisor = Supervisor(
        scheduler, journal, clock=clock, sleep=clock.sleep,
        cycle_seconds=10.0, max_seconds=1000.0,
        stop_requested=lambda: scheduler.calls >= 2)
    report = supervisor.run()
    assert report.cycles == 2
    assert report.stopped_because == "kill_switch"


def test_supervisor_calls_the_refresher_once_per_cycle():
    clock = FakeClock()
    journal = ResearchJournal(":memory:")
    calls: list[int] = []
    scheduler = FakeScheduler([_result(1), _result(1)])
    supervisor = Supervisor(
        scheduler, journal, refresher=lambda: calls.append(1),
        clock=clock, sleep=clock.sleep, cycle_seconds=0.0, max_cycles=2)
    supervisor.run()
    assert len(calls) == 2


def test_supervisor_logs_cycle_progress(caplog):
    caplog.set_level(logging.INFO)
    clock = FakeClock()
    journal = ResearchJournal(":memory:")
    scheduler = FakeScheduler([_result(2)])
    supervisor = Supervisor(
        scheduler, journal, clock=clock, sleep=clock.sleep,
        cycle_seconds=0.0, max_cycles=1)
    supervisor.run()
    assert "cycle 1 completed" in caplog.text
    assert "supervisor stop" in caplog.text


def test_supervisor_logs_each_scheduler_step(caplog):
    caplog.set_level(logging.INFO)
    result = SchedulerResult(
        steps=[{
            "kind": "gather_evidence", "target": "toy",
            "status": "completed", "summary": "gathered 50 rows",
            "approved": True, "evidence_id": "ev_1"}],
        stopped_because="max_steps", completed=1, blocked=0,
        needs_review=0, cancelled=0, recovered=0, duration_seconds=0.0,
        audit_events=0, queued_remaining=0)
    clock = FakeClock()
    journal = ResearchJournal(":memory:")
    scheduler = FakeScheduler([result])
    supervisor = Supervisor(
        scheduler, journal, clock=clock, sleep=clock.sleep,
        cycle_seconds=0.0, max_cycles=1)
    supervisor.run()
    assert "step 1: gather_evidence -> toy: completed" in caplog.text
    assert "evidence=ev_1" in caplog.text


def test_supervisor_logs_errors(caplog):
    caplog.set_level(logging.INFO)
    clock = FakeClock()
    journal = ResearchJournal(":memory:")
    scheduler = FakeScheduler([RuntimeError("boom"), _result(1)])
    supervisor = Supervisor(
        scheduler, journal, clock=clock, sleep=clock.sleep,
        cycle_seconds=0.0, max_cycles=2)
    supervisor.run()
    assert "cycle 1 failed" in caplog.text


def test_parse_duration_supports_minutes_hours_and_days():
    assert parse_duration("30m") == 1800.0
    assert parse_duration("1h") == 3600.0
    assert parse_duration("6h") == 21600.0
    assert parse_duration("1d") == 86400.0
    assert parse_duration("7d") == 604800.0
    with pytest.raises(ValueError):
        parse_duration("7")
    with pytest.raises(ValueError):
        parse_duration("0h")


def test_stop_file_guard_refuses_and_can_clear(tmp_path):
    stop = tmp_path / "NIA_STOP"
    assert _stop_file_guard(stop, False) is True
    stop.write_text("stop", encoding="utf-8")
    assert _stop_file_guard(stop, False) is False
    assert stop.exists()
    assert _stop_file_guard(stop, True) is True
    assert not stop.exists()


def test_supervisor_notifies_observer():
    events = []
    clock = FakeClock()
    journal = ResearchJournal(":memory:")
    scheduler = FakeScheduler([_result(1)])
    supervisor = Supervisor(
        scheduler, journal, clock=clock, sleep=clock.sleep,
        cycle_seconds=0.0, max_cycles=1,
        observer=lambda event, payload: events.append(event))
    supervisor.run()
    assert events[0] == "supervisor_start"
    assert "cycle_start" in events
    assert "cycle_end" in events
    assert events[-1] == "supervisor_stop"


def test_supervisor_requires_a_bound():
    journal = ResearchJournal(":memory:")
    scheduler = FakeScheduler([])
    with pytest.raises(ValueError):
        Supervisor(scheduler, journal)
