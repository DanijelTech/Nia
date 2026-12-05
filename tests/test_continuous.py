from io import StringIO

import numpy as np

from nia.core.evidence import Evidence
from nia.core.mechanism import Entity, Law, Mechanism, Prediction
from nia.core.network import MechanismNetwork
from nia.expression import Binary, Param, Var
from nia.logging import VerboseJournal
from nia.memory import MemoryStore
from nia.research import ContinuousResearcher, ResearchJournal
from nia.data import load_dataset
from nia.observation import (
    ObservationBatch, ObservationFinding, ObservationReport, ObservationSource,
)
from nia.research.agenda import ResearchQuestion
from nia.uncertainty import Gaussian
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


def _forgettable_mechanism() -> Mechanism:
    law = Law("l", ["x"], ["y"], {"y": Binary("mul", Param("a"), Var("x"))},
              {"a": Gaussian([2.0], [[0.01]])})
    return Mechanism(
        id="m", name="m", domain="toy",
        entities=[Entity("x"), Entity("y")], laws=[law],
        causal_edges=[("x", "y")], evidence_ids=["ev1", "ev2", "ev3"],
        predictions=[Prediction("p", {"x": 1.0}, {"y": 2.0},
                                {"y": (1.5, 2.5)}, status="supported",
                                supporting_evidence=["ev1"])])


def test_continuous_researcher_forgets_and_logs_the_next_question():
    stream = StringIO()
    verbose = VerboseJournal(stream=stream)
    scheduler = FakeScheduler([_result()])
    mechanism = _forgettable_mechanism()
    scheduler.memory.put_mechanism(mechanism, tier=3)
    for evidence_id in ("ev1", "ev2", "ev3"):
        scheduler.memory.put_evidence(Evidence(
            evidence_id, "intervention", "obs", {"x": np.array([1.0])},
            context={"source": "intervention"}))
    scheduler.agenda = type("Agenda", (), {
        "next_question": lambda self: ResearchQuestion(
            "test_prediction", "m", 0.75, "because a prediction is untested")})()
    journal = ResearchJournal(":memory:")
    researcher = ContinuousResearcher(
        scheduler, journal, verbose,
        max_cycles=1, cycle_seconds=0.0, idle_seconds=0.0)
    report = researcher.run()
    text = stream.getvalue()
    assert "memory/forget" in text
    assert "next_question/test_prediction" in text
    assert "because a prediction is untested" in text
    assert scheduler.memory.count_by_tier().get(4) == 2
    assert report.verbose_records > 0
    journal.close()


def test_continuous_researcher_runs_observation_and_enqueues_questions():
    stream = StringIO()
    verbose = VerboseJournal(stream=stream)
    scheduler = FakeScheduler([_result()])
    scheduler.journal = ResearchJournal(":memory:")
    source = ObservationSource.from_dataset(
        load_dataset("trees"), name="trees", license="CC0",
        citation="bundled trees")
    question = ResearchQuestion(
        "repair", "toy", 1.0, "observation contradicts the mechanism")
    report = ObservationReport(
        source=source, rows_observed=31, rows_archived=8,
        findings=[
            ObservationFinding(source="trees", kind="supports",
                               summary="mechanism passed", mechanism_id="toy"),
            ObservationFinding(source="trees", kind="contradicts",
                               summary="mechanism failed", mechanism_id="toy",
                               question=question),
        ],
        evidence_ids=["ev_observation"])
    researcher = ContinuousResearcher(
        scheduler, ResearchJournal(":memory:"), verbose,
        max_cycles=1, cycle_seconds=0.0, idle_seconds=0.0,
        observation=lambda: ObservationBatch(reports=[report]),
        observe_every_cycles=1)
    result = researcher.run()
    text = stream.getvalue()
    assert "observation/supports" in text
    assert "observation/contradicts" in text
    assert "question/observation" in text
    assert result.observation_findings == 2
    assert scheduler.journal.queue_stats().get("queued", 0) == 0
    scheduler.journal.close()


class MutatingScheduler(FakeScheduler):
    def __init__(self, results, mechanism):
        super().__init__(results)
        self._mechanism = mechanism

    def run(self, max_steps=None, max_seconds=None):
        result = super().run(max_steps, max_seconds)
        self.network.add(self._mechanism)
        return result


def test_continuous_logs_cycle_plan_hierarchy_and_network_changes():
    stream = StringIO()
    verbose = VerboseJournal(stream=stream)
    mechanism = _forgettable_mechanism()
    scheduler = MutatingScheduler([_result()], mechanism)
    scheduler.agenda = type("Agenda", (), {
        "next_question": lambda self: ResearchQuestion(
            "test_prediction", "m", 0.75, "because a prediction is untested")})()
    journal = ResearchJournal(":memory:")
    researcher = ContinuousResearcher(
        scheduler, journal, verbose,
        max_cycles=1, cycle_seconds=0.0, idle_seconds=0.0)
    researcher.run()
    text = stream.getvalue()
    assert "question/test_prediction" in text
    assert "hierarchy/audit" in text
    assert "update/registered" in text
    journal.close()


def test_continuous_forgets_under_resource_pressure():
    from nia.resources import ResourceBudget, ResourceGovernor

    stream = StringIO()
    verbose = VerboseJournal(stream=stream)
    scheduler = FakeScheduler([_result()])
    scheduler.memory.put_mechanism(_forgettable_mechanism(), tier=3)
    governor = ResourceGovernor(budget=ResourceBudget(
        ram_bytes=10 ** 12, disk_bytes=1, vram_bytes=10 ** 12))
    journal = ResearchJournal(":memory:")
    researcher = ContinuousResearcher(
        scheduler, journal, verbose, governor=governor,
        forget_every_cycles=0,
        max_cycles=1, cycle_seconds=0.0, idle_seconds=0.0)
    researcher.run()
    text = stream.getvalue()
    assert "memory/pressure" in text
    assert "memory/forget" in text
    journal.close()


def test_verbose_journal_is_bounded():
    journal = VerboseJournal(stream=StringIO(), max_records=2)
    for index in range(5):
        journal.record("test", "record", None, str(index))
    assert len(journal.records) == 2


def test_continuous_runs_aggressive_falsification_each_cycle():
    stream = StringIO()
    verbose = VerboseJournal(stream=stream)
    scheduler = FakeScheduler([_result()])
    calls = []

    def aggressive():
        calls.append(1)
        return {"status": "refuted", "summary": "found a counterexample",
                "question": {"target": "m"}}

    journal = ResearchJournal(":memory:")
    researcher = ContinuousResearcher(
        scheduler, journal, verbose, max_cycles=1,
        cycle_seconds=0.0, idle_seconds=0.0,
        aggressive_falsification=aggressive)
    researcher.run()
    assert calls == [1]
    assert "falsification/aggressive" in stream.getvalue()
    journal.close()


def test_continuous_skips_duplicate_aggressive_falsification():
    stream = StringIO()
    verbose = VerboseJournal(stream=stream)
    result = SchedulerResult(
        steps=[{"kind": "falsify_aggressively", "target": "toy",
                "status": "refuted", "summary": "already tested",
                "approved": True}],
        stopped_because="max_steps", completed=0, blocked=0,
        needs_review=0, cancelled=0, recovered=0, duration_seconds=0.0,
        audit_events=1, queued_remaining=0)
    scheduler = FakeScheduler([result])
    calls = []
    journal = ResearchJournal(":memory:")
    researcher = ContinuousResearcher(
        scheduler, journal, verbose, max_cycles=1,
        cycle_seconds=0.0, idle_seconds=0.0,
        aggressive_falsification=lambda: calls.append(1) or {})
    researcher.run()
    assert calls == []
    assert "aggressive_skipped" in stream.getvalue()
    journal.close()


def test_continuous_runs_open_web_observation():
    from nia.web import WebObservationReport, WebPage

    stream = StringIO()
    verbose = VerboseJournal(stream=stream)
    scheduler = FakeScheduler([_result()])
    page = WebPage(
        url="https://example.org/", final_url="https://example.org/",
        title="Example", meta={}, links=[], json_ld=[], tables=[],
        text_excerpt="bounded", content_type="text/html",
        sha256="a" * 64, fetched_at="2026-01-01T00:00:00+00:00")
    report = WebObservationReport(
        seeds=["https://example.org/"], pages=[page], claims=[],
        errors=[])
    journal = ResearchJournal(":memory:")
    researcher = ContinuousResearcher(
        scheduler, journal, verbose, max_cycles=1,
        cycle_seconds=0.0, idle_seconds=0.0,
        web_observation=lambda: report, web_observe_every_cycles=1)
    result = researcher.run()
    text = stream.getvalue()
    assert "web/report" in text
    assert "web/page" in text
    assert result.web_pages == 1
    assert result.web_claims == 0
    journal.close()
