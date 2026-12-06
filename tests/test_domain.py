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


def _page_with_table(headers, rows, text="", url="https://example.org/table"):
    return WebPage(
        url=url, final_url=url, title="table", meta={}, links=[],
        json_ld=[], tables=[WebTable(headers=list(headers), rows=rows)],
        text_excerpt=text, content_type="text/html",
        sha256="b" * 64, fetched_at="2026-01-01T00:00:00+00:00")


def _prose_page(text, url="https://example.org/prose"):
    return WebPage(
        url=url, final_url=url, title="prose", meta={}, links=[],
        json_ld=[], tables=[], text_excerpt=text, content_type="text/html",
        sha256="c" * 64, fetched_at="2026-01-01T00:00:00+00:00")


def test_inducer_rejects_trivial_and_reverse_laws():
    identity = _page_with_table(
        ["x (m)", "y (m)"],
        [[str(index), str(index + 1)] for index in range(1, 31)])
    assert MechanismInducer().induce_pages([identity], "toy") == []

    scaling = _page_with_table(
        ["x (m)", "y (m)"],
        [[str(index), str(2.0 * index + 1.0)] for index in range(1, 31)])
    assert MechanismInducer().induce_pages([scaling], "toy")

    reverse = _page_with_table(
        ["WS2M", "WS10M"],
        [[str(index), str(2.0 * index)] for index in range(1, 31)])
    mechanisms = MechanismInducer().induce_pages([reverse], "toy")
    assert len([m for m in mechanisms if len(m.laws[0].inputs) == 1]) == 1


def test_inducer_attaches_table_evidence(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    inducer = MechanismInducer(memory=memory)
    mechanisms = inducer.induce_pages([_page()], "toy")
    assert mechanisms
    assert mechanisms[0].evidence_ids
    evidence = memory.get_evidence(mechanisms[0].evidence_ids[0])
    assert evidence.context["source_url"] == "https://example.org/table"
    memory.close()


def test_inducer_builds_qualitative_mechanism_from_prose():
    page = _prose_page(
        "Pressure increases temperature. Density decreases flow.")
    mechanisms = MechanismInducer().induce_pages([page], "toy")
    qualitative = [m for m in mechanisms if m.qualitative_relations]
    assert qualitative
    relations = {
        (relation.source, relation.target, relation.sign)
        for mechanism in qualitative
        for relation in mechanism.qualitative_relations
    }
    assert ("Pressure", "temperature", "+") in relations
    assert ("Density", "flow", "-") in relations


def test_inducer_builds_constant_from_prose_records():
    page = _prose_page(
        "The speed of sound in air is 343 m/s. "
        "The speed of sound in air is 344 m/s.")
    mechanisms = MechanismInducer().induce_pages([page], "toy")
    constants = [m for m in mechanisms
                 if m.laws and m.laws[0].form == "constant"]
    assert constants
    value = constants[0].predict({}).values["speed of sound in air"]
    assert 343.0 <= value <= 344.0


def test_known_law_matcher_recovers_ideal_gas():
    from nia.domain.known_laws import KnownLawMatcher

    rows = []
    for index in range(50):
        temperature = 200.0 + 4.0 * index
        volume = 0.01 + 0.0008 * index
        pressure = 8.314 * temperature / volume
        rows.append([str(pressure), str(volume), str(temperature)])
    page = _page_with_table(
        ["Pressure (Pa)", "Volume (m^3)", "Temperature (K)"], rows)
    tables = ClaimTableBuilder().from_page(page)
    mechanisms = KnownLawMatcher().match_tables(tables, "toy")
    assert mechanisms
    law = mechanisms[0].laws[0]
    assert law.form == "ratio_law"
    assert float(law.params["k"].mean()[0]) == pytest.approx(8.314, rel=0.01)


def test_explorer_switches_strategy_and_records_attempts(tmp_path):
    from nia.domain import DomainExplorer

    memory = MemoryStore(tmp_path / "memory.sqlite")
    store = DomainStore(memory)
    session = DomainSession(id="toy", name="toy", mode="domain_only")
    explorer = DomainExplorer(store)
    explorer.explore_pages(
        session, [_prose_page("Pressure increases temperature.")])
    assert session.mechanisms
    strategies = session.metadata["induction"]["strategies"]
    assert any(strategy["strategy"] == "claims_and_qualitative"
               and strategy["mechanisms"] > 0 for strategy in strategies)
    memory.close()


def test_explorer_records_strategy_exhausted_and_next_queries(tmp_path):
    from nia.domain import DomainExplorer

    memory = MemoryStore(tmp_path / "memory.sqlite")
    store = DomainStore(memory)
    session = DomainSession(id="toy", name="toy", mode="domain_only")
    explorer = DomainExplorer(store)
    explorer.explore_pages(session, [_prose_page("Water is wet.")])
    assert any(gap["kind"] == "strategy_exhausted" for gap in session.gaps)
    assert session.metadata["next_queries"]
    proposals = ExperimentProposer().propose(session)
    kinds = {proposal.kind for proposal in proposals}
    assert "search" in kinds
    assert "review" in kinds
    memory.close()
