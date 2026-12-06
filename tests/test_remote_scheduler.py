import numpy as np
import pytest

from nia.core.evidence import Evidence
from nia.core.mechanism import (
    Entity, Law, Mechanism, Prediction, ValidityCondition,
)
from nia.core.network import MechanismNetwork
from nia.data import ColumnSpec, DatasetSchema, RemoteSource, SourceRegistry
from nia.data.bootstrap import (
    bootstrap_from_source,
    bootstrap_targets_from_source,
)
from nia.data.io import CsvLayout
from nia.expression import Binary, Param, Var
from nia.memory import MemoryStore
from nia.research import DenyExternalActions, ResearchJournal, ResearchScheduler
from nia.research.agenda import ResearchAgenda, ResearchQuestion
from nia.research.remote import RemoteSourceResolver
from nia.uncertainty import Gaussian


def _schema() -> DatasetSchema:
    return DatasetSchema(
        name="toy",
        columns=[ColumnSpec("x", "m", "input", 0.0, 10.0),
                 ColumnSpec("y", "m", "target")],
        target="y",
    )


def _mechanism() -> Mechanism:
    law = Law(
        "toy_law", ["x"], ["y"],
        {"y": Binary("mul", Param("a"), Var("x"))},
        {"a": Gaussian([2.0], [[0.01]])})
    mechanism = Mechanism(
        id="toy_mechanism", name="toy", domain="toy",
        entities=[Entity("x"), Entity("y")],
        laws=[law], causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 10.0)],
    )
    mechanism.predictions.append(Prediction(
        "prediction at x=1", {"x": 1.0}, {"y": 2.0}, {"y": (1.0, 3.0)}))
    return mechanism


def _source() -> RemoteSource:
    return RemoteSource(
        name="toy_remote",
        url="https://data.example.org/toy.csv",
        schema=_schema(),
        license="test",
        citation="test",
        layout=CsvLayout(),
    )


def _csv_body(rows: int = 40) -> bytes:
    lines = ["x,y"]
    for index in range(rows):
        x = float(index % 10)
        noise = 0.8 * ((index % 7) - 3)
        lines.append(f"{x},{2.0 * x + noise}")
    return ("\n".join(lines) + "\n").encode("utf-8")


class FakeTransport:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.calls = 0

    def fetch(self, url: str, timeout_seconds: float,
              max_bytes: int) -> tuple[str, dict[str, str], bytes]:
        self.calls += 1
        return url, {"content-type": "text/csv"}, self.body


def test_scheduler_resolves_remote_source_and_gathers_evidence(tmp_path):
    mechanism = _mechanism()
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    journal = ResearchJournal(tmp_path / "journal.db")
    transport = FakeTransport(_csv_body())
    resolver = RemoteSourceResolver(
        SourceRegistry([_source()]), transport=transport)
    scheduler = ResearchScheduler(
        network, memory, None, journal,
        approval=DenyExternalActions(allow_external=True),
        max_steps=1, resolver=resolver, rng=np.random.default_rng(0))
    result = scheduler.run()
    assert result.completed == 1
    assert result.steps[0]["kind"] == "gather_evidence"
    assert transport.calls == 1
    assert mechanism.evidence_ids
    assert journal.stats()["events"] >= 2


def test_default_policy_denies_remote_evidence_before_any_fetch(tmp_path):
    mechanism = _mechanism()
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    journal = ResearchJournal(tmp_path / "journal.db")
    transport = FakeTransport(_csv_body())
    resolver = RemoteSourceResolver(
        SourceRegistry([_source()]), transport=transport)
    scheduler = ResearchScheduler(
        network, memory, None, journal,
        approval=DenyExternalActions(),
        max_steps=1, resolver=resolver, rng=np.random.default_rng(0))
    result = scheduler.run()
    assert result.blocked == 1
    assert transport.calls == 0
    assert not mechanism.evidence_ids


def test_resolver_rejects_a_source_with_a_different_schema():
    other = RemoteSource(
        name="other",
        url="https://data.example.org/other.csv",
        schema=DatasetSchema(
            name="other", target="z",
            columns=[ColumnSpec("x", "m", "input"),
                     ColumnSpec("z", "m", "target")]),
        license="test",
        citation="test",
        layout=CsvLayout(),
    )
    resolver = RemoteSourceResolver(SourceRegistry([other]))
    question = ResearchQuestion(
        "gather_evidence", "toy_mechanism", 0.8, "test")
    assert resolver.resolve(question, _mechanism()) is None


def test_resolver_refreshes_cached_adapters():
    resolver = RemoteSourceResolver(
        SourceRegistry([_source()]), transport=FakeTransport(_csv_body()))
    question = ResearchQuestion(
        "gather_evidence", "toy_mechanism", 0.8, "test")
    adapter = resolver.resolve(question, _mechanism())
    assert adapter is not None
    adapter.observe(4, np.random.default_rng(0))
    assert adapter.snapshot is not None
    resolver.refresh_all()
    assert adapter.snapshot is None


def test_observational_prediction_supports_a_nearby_observation(tmp_path):
    mechanism = _mechanism()
    mechanism.evidence_ids.append("ev_seed")
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    journal = ResearchJournal(tmp_path / "journal.db")
    lines = ["x,y"]
    for index in range(20):
        x = float(index % 10)
        lines.append(f"{x},{2.0 * x}")
    transport = FakeTransport(("\n".join(lines) + "\n").encode("utf-8"))
    resolver = RemoteSourceResolver(
        SourceRegistry([_source()]), transport=transport)
    scheduler = ResearchScheduler(
        network, memory, None, journal,
        approval=DenyExternalActions(allow_external=True),
        max_steps=1, resolver=resolver, rng=np.random.default_rng(0))
    result = scheduler.run()
    assert result.steps[0]["kind"] == "test_prediction"
    assert mechanism.predictions[0].status == "supported"
    assert result.steps[0]["status"] == "supported"


def test_observational_prediction_is_inconclusive_far_from_data(tmp_path):
    mechanism = _mechanism()
    mechanism.evidence_ids.append("ev_seed")
    mechanism.predictions[0].inputs = {"x": 100.0}
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    journal = ResearchJournal(tmp_path / "journal.db")
    lines = ["x,y"]
    for index in range(20):
        x = float(index % 10)
        lines.append(f"{x},{2.0 * x}")
    transport = FakeTransport(("\n".join(lines) + "\n").encode("utf-8"))
    resolver = RemoteSourceResolver(
        SourceRegistry([_source()]), transport=transport)
    scheduler = ResearchScheduler(
        network, memory, None, journal,
        approval=DenyExternalActions(allow_external=True),
        max_steps=1, resolver=resolver, rng=np.random.default_rng(0))
    result = scheduler.run()
    assert result.steps[0]["kind"] == "test_prediction"
    assert result.steps[0]["status"] == "inconclusive"
    assert mechanism.predictions[0].status == "inconclusive"


def test_bootstrap_targets_yields_more_than_one_mechanism_per_source():
    schema = DatasetSchema(
        name="multi",
        columns=[ColumnSpec("x", "m", "input", 0.0, 10.0),
                 ColumnSpec("y", "m", "target"),
                 ColumnSpec("z", "m", "input")],
        target="y")
    source = RemoteSource(
        name="multi_remote",
        url="https://data.example.org/multi.csv",
        schema=schema,
        license="test",
        citation="test",
        layout=CsvLayout())
    lines = ["x,y,z"]
    for index in range(40):
        x = float(index % 10)
        lines.append(
            f"{x},{2.0 * x + 0.8 * ((index % 7) - 3)},"
            f"{3.0 * x + 0.8 * ((index % 5) - 2)}")
    transport = FakeTransport(("\n".join(lines) + "\n").encode("utf-8"))
    network = MechanismNetwork()
    memory = MemoryStore()
    results, errors = bootstrap_targets_from_source(
        SourceRegistry([source]), "multi_remote", network, memory,
        targets=("y", "z"), transport=transport, max_nodes=3, cap=100,
        rng=np.random.default_rng(0))
    assert len(results) + len(errors) == 2
    assert len(results) >= 1
    assert len(network) == len(results)
    assert transport.calls == 1


def test_bootstrap_registers_a_mechanism_in_network_and_memory():
    network = MechanismNetwork()
    memory = MemoryStore()
    transport = FakeTransport(_csv_body())
    result = bootstrap_from_source(
        SourceRegistry([_source()]), "toy_remote", network, memory,
        transport=transport, max_nodes=3, cap=100,
        rng=np.random.default_rng(0))
    assert result.mechanism is not None
    assert result.mechanism.id in network
    stored = memory.get_mechanism(result.mechanism.id)
    assert stored.id == result.mechanism.id


def test_agenda_requests_fresh_evidence_when_evidence_is_stale():
    mechanism = _mechanism()
    mechanism.evidence_ids.append("ev_old")
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    memory.put_evidence(Evidence(
        id="ev_old", source="test", description="old evidence",
        data={"x": np.array([1.0])}, context={}))
    agenda = ResearchAgenda(
        network, memory=memory, evidence_max_age_seconds=10.0,
        clock=lambda: 1.0e12)
    questions = agenda.questions()
    stale = [question for question in questions
             if question.kind == "gather_evidence"
             and "older than" in question.rationale]
    assert stale


def test_agenda_derives_predictions_before_stale_evidence():
    mechanism = _mechanism()
    mechanism.predictions.clear()
    mechanism.evidence_ids.append("ev_old")
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    memory.put_evidence(Evidence(
        id="ev_old", source="test", description="old evidence",
        data={"x": np.array([1.0])}, context={}))
    agenda = ResearchAgenda(
        network, memory=memory, evidence_max_age_seconds=10.0,
        clock=lambda: 1.0e12)
    questions = agenda.questions()
    assert any(question.kind == "derive_predictions"
               and question.score == 0.95 for question in questions)
    assert not any(question.kind == "gather_evidence"
                   and "older than" in question.rationale
                   for question in questions)


def test_agenda_staleness_requires_memory_and_positive_age():
    network = MechanismNetwork()
    with pytest.raises(ValueError):
        ResearchAgenda(network, evidence_max_age_seconds=10.0)
    with pytest.raises(ValueError):
        ResearchAgenda(network, memory=MemoryStore(),
                       evidence_max_age_seconds=0.0)


def test_resolver_serves_validity_boundary_questions():
    resolver = RemoteSourceResolver(SourceRegistry([_source()]))
    question = ResearchQuestion(
        "probe_validity_boundary", "toy_mechanism", 0.6, "test")
    assert resolver.resolve(question, _mechanism()) is not None
