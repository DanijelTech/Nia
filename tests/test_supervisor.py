import logging

import pytest

from nia.research.autonomy import ResearchJournal
from nia.research.scheduler import SchedulerResult
from nia.research.supervisor import Supervisor
from nia.supervise import parse_duration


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


def test_supervisor_requires_a_bound():
    journal = ResearchJournal(":memory:")
    scheduler = FakeScheduler([])
    with pytest.raises(ValueError):
        Supervisor(scheduler, journal)
