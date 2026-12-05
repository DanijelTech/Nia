import pytest

from nia.core import Entity, Law, Mechanism, ValidityCondition
from nia.domain import (
    ClaimTableBuilder, DomainSession, DomainStore,
    ExperimentProposer, MechanismInducer, OpenDomainSession,
    PrincipleBuilder,
)
from nia.domain.cli import main as domain_main
from nia.expression import Binary, Param, Var
from nia.memory import MemoryStore
from nia.research import ResearchJournal
from nia.uncertainty import Gaussian
from nia.web import WebPage, WebTable


def _page() -> WebPage:
    rows = [[str(index), str(2.0 * index + 1.0)] for index in range(1, 31)]
    return WebPage(
        url="https://example.org/table", final_url="https://example.org/table",
        title="table", meta={}, links=[], json_ld=[],
        tables=[WebTable(headers=["x (m)", "y (m)"], rows=rows)],
        text_excerpt="", content_type="text/html",
        sha256="a" * 64, fetched_at="2026-01-01T00:00:00+00:00")


def _linear(mid: str, domain: str) -> Mechanism:
    return Mechanism(
        id=mid, name=mid, domain=domain,
        entities=[Entity("x"), Entity("z"), Entity("y")],
        laws=[Law("l", ["x"], ["y"],
                  {"y": Binary("mul", Param("a"), Var("x"))},
                  {"a": Gaussian([2.0], [[1e-6]])},
                  form="linear_law")],
        causal_edges=[("x", "y"), ("z", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 1.0, 30.0)])


def test_claim_table_builder_and_mechanism_inducer():
    tables = ClaimTableBuilder().from_page(_page())
    assert len(tables) == 1
    assert "x (m)" in tables[0].data
    mechanisms = MechanismInducer().induce(tables, "toy")
    assert mechanisms
    mechanism = mechanisms[0]
    assert mechanism.laws
    assert mechanism.predictions
    assert mechanism.validity_conditions
    assert mechanism.validate() == []
    prediction = mechanism.predict({"x (m)": 5.0})
    assert prediction.valid
    assert prediction.values["y (m)"] == pytest.approx(11.0)
    assert any("web-derived" in limitation
               for limitation in mechanism.limitations)


def test_domain_session_persists_and_resumes(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    store = DomainStore(memory)
    session = DomainSession(
        id="toy_2026", name="toy", mode="domain_only",
        seed_urls=["https://example.org/"])
    session.add_mechanism(_linear("m", "toy"))
    store.save(session)
    restored = store.load("toy_2026")
    assert restored.name == "toy"
    assert len(restored.mechanisms) == 1
    assert restored.network().get("m").predict({"x": 2.0}).values["y"] == 4.0
    assert store.list_sessions()
    memory.close()


def test_experiment_proposer_and_principle_builder(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    first = DomainSession(id="a", name="a", mode="domain_only")
    first.add_mechanism(_linear("a_m", "a"))
    second = DomainSession(id="b", name="b", mode="general")
    second.add_mechanism(_linear("b_m", "b"))
    proposals = ExperimentProposer().propose(first)
    assert proposals
    assert {proposal.kind for proposal in proposals} & {
        "validity", "mental", "discriminate", "measure"}
    report = PrincipleBuilder().build([first, second])
    assert report.principles
    assert report.links
    assert first.cross_domain_links
    memory.close()


def test_open_domain_session_runs_and_saves(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    store = DomainStore(memory)
    journal = ResearchJournal(tmp_path / "journal.sqlite")
    session = DomainSession(id="run", name="run", mode="domain_only")
    session.add_mechanism(_linear("run_m", "run"))
    store.save(session)
    result = OpenDomainSession(session, store, journal).run(cycles=1)
    assert result["cycles"] == 1
    assert store.load("run").metadata["last_cycle"] == 1
    journal.close()
    memory.close()


def test_domain_cli_status(tmp_path, capsys):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    store = DomainStore(memory)
    session = DomainSession(id="status", name="status", mode="domain_only")
    session.add_mechanism(_linear("s_m", "status"))
    store.save(session)
    memory.close()
    assert domain_main([
        "--domain-status", "status",
        "--memory", str(tmp_path / "memory.sqlite"),
        "--journal", str(tmp_path / "journal.sqlite"),
        "--json"]) == 0
    output = capsys.readouterr().out
    assert '"name": "status"' in output
    assert "s_m" in output


def test_web_mechanism_is_not_promoted_without_independent_support(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    mechanism = MechanismInducer().induce(
        ClaimTableBuilder().from_page(_page()), "toy")[0]
    memory.put_mechanism(mechanism, tier=3)
    assert memory.promote_supported() == []
    memory.close()
