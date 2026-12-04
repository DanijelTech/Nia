from io import StringIO

from nia.core.network import MechanismNetwork
from nia.logging import VerboseJournal
from nia.memory import MemoryStore
from nia.research import ContinuousResearcher, ResearchJournal
from nia.research.scheduler import SchedulerResult


class FakeScheduler:
    def __init__(self, results):
        self.results = list(results)
        self.network = MechanismNetwork()
        self.memory = MemoryStore()
        self.calls = 0

    def run(self, max_steps=None, max_seconds=None):
        self.calls += 1
        return self.results.pop(0)


def _result() -> SchedulerResult:
    return SchedulerResult(
        steps=[{
            "kind": "derive_predictions", "target": "toy",
            "status": "completed", "summary": "derived one prediction",
            "approved": True}],
        stopped_because="max_steps", completed=1, blocked=0,
        needs_review=0, cancelled=0, recovered=0, duration_seconds=0.0,
        audit_events=1, queued_remaining=0)


def test_continuous_researcher_logs_each_cycle_and_stops():
    stream = StringIO()
    verbose = VerboseJournal(stream=stream)
    scheduler = FakeScheduler([_result(), _result()])
    journal = ResearchJournal(":memory:")
    researcher = ContinuousResearcher(
        scheduler, journal, verbose,
        max_cycles=2, cycle_seconds=0.0, idle_seconds=0.0)
    report = researcher.run()
    assert report.cycles == 2
    assert report.completed == 2
    assert report.verbose_records >= 6
    text = stream.getvalue()
    assert "continuous research started" in text
    assert "derive_predictions" in text
    assert "metacognition/assessment" in text
    assert "stopped" in text
    journal.close()


def test_continuous_researcher_stops_on_switch_before_a_cycle():
    stream = StringIO()
    verbose = VerboseJournal(stream=stream)
    scheduler = FakeScheduler([])
    journal = ResearchJournal(":memory:")
    researcher = ContinuousResearcher(
        scheduler, journal, verbose, stop_requested=lambda: True,
        max_cycles=5, cycle_seconds=0.0, idle_seconds=0.0)
    report = researcher.run()
    assert report.cycles == 0
    assert report.stopped_because == "kill_switch"
    journal.close()


def test_main_dispatches_continuous(monkeypatch):
    import nia.__main__ as cli
    import nia.run_continuous as continuous

    captured = {}

    def fake_main(argv):
        captured["argv"] = argv
        return 0

    monkeypatch.setattr(continuous, "main", fake_main)
    assert cli.main(["--continuous", "--verbose", "--journal", "x.db"]) == 0
    assert captured["argv"] == ["--verbose", "--journal", "x.db"]
