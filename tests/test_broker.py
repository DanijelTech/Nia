import json

import numpy as np
import pytest

from nia.core.network import MechanismNetwork
from nia.data import ColumnSpec, DatasetSchema
from nia.data.io import CsvLayout
from nia.data.sources import RemoteSource, SourceRegistry
from nia.memory import MemoryStore
from nia.observation import (
    Claim, ClaimExtractor, ConceptGraph, ConceptMapper, ObservationBroker,
    ObservationNeed, ObservationPipeline, check_claim, evaluate_claims,
)


def _source(target: str = "y", name: str = "toy") -> RemoteSource:
    columns = [
        ColumnSpec("x", "m", role="input", minimum=0.0, maximum=10.0),
        ColumnSpec("y", "m", role="input" if target != "y" else "target",
                   minimum=0.0, maximum=20.0),
        ColumnSpec("z", "s", role="target" if target == "z" else "input",
                   minimum=0.0, maximum=20.0),
    ]
    return RemoteSource(
        name=name,
        url=f"https://data.example.org/{name}.csv",
        schema=DatasetSchema(
            name=name, columns=columns, target=target,
            source="test", license="CC0", citation="toy source"),
        license="CC0",
        citation="toy source",
        layout=CsvLayout())


class _Transport:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def fetch(self, url: str, timeout_seconds: float, max_bytes: int):
        return url, {"content-type": "text/csv"}, self.body


def _csv(rows: int = 40) -> bytes:
    lines = ["x,y,z"]
    for index in range(rows):
        x = index / 4.0
        lines.append(f"{x},{2.0 * x},{x}")
    return ("\n".join(lines) + "\n").encode()


def _broker(rows: int = 40):
    memory = MemoryStore()
    pipeline = ObservationPipeline(
        MechanismNetwork(), memory, max_rows=8, min_rows=20)
    registry = SourceRegistry([_source()])
    broker = ObservationBroker(
        registry, pipeline, transport=_Transport(_csv(rows)), memory=memory)
    return broker, pipeline, memory


def test_rank_sources_matches_target_and_inputs():
    broker, _, _ = _broker()
    need = ObservationNeed(
        "toy", "y", ("x",), min_rows=20, units={"x": "m"})
    matches = broker.rank_sources(need)
    assert len(matches) == 1
    assert matches[0].target_exact
    assert not matches[0].retargeted
    assert matches[0].covered_inputs == ["x"]
    assert matches[0].score == pytest.approx(1.0)


def test_rank_sources_retargets_a_measured_column():
    broker, _, _ = _broker()
    registry = SourceRegistry([_source(target="z")])
    broker.registry = registry
    need = ObservationNeed("toy", "y", ("x",))
    matches = broker.rank_sources(need)
    assert len(matches) == 1
    assert not matches[0].target_exact
    assert matches[0].retargeted
    assert matches[0].effective_name == "toy__y"


def test_rank_sources_rejects_uncovered_need():
    broker, _, _ = _broker()
    need = ObservationNeed("toy", "missing", ("x",))
    assert broker.rank_sources(need) == []


def test_observe_builds_bounded_evidence_concepts_and_claims():
    broker, _, memory = _broker()
    need = ObservationNeed("toy", "y", ("x",), units={"x": "m"})
    result = broker.observe(need)
    assert result.errors == []
    assert len(result.matches) == 1
    assert result.reports
    assert result.reports[0].rows_observed == 40
    assert result.reports[0].rows_archived <= 8
    node_ids = {concept.id for concept in result.concept_graph.nodes()}
    assert "source:toy" in node_ids
    assert "quantity:toy:x" in node_ids
    assert "quantity:toy:y" in node_ids
    assert "unit:m" in node_ids
    assert result.claims
    assert result.claim_report.hypotheses
    counts = result.claim_report.counts()
    assert counts["declared"] >= 2
    assert counts["supported"] >= 1
    assert memory.get("concept_graph:toy").kind == "concept_graph"
    assert memory.get("claims:toy").kind == "claim_report"
    json.dumps(result.to_dict(), default=str)


def test_claim_range_and_relation_falsification():
    data = {"x": np.linspace(0.0, 2.0, 20), "y": np.linspace(0.0, 4.0, 20)}
    supported = check_claim(Claim(
        "r1", "range", "x", "within", (0.0, 2.0),
        details={"low": 0.0, "high": 2.0}), data)
    assert supported.status == "supported"
    refuted = check_claim(Claim(
        "r2", "range", "x", "within", (0.0, 1.0),
        details={"low": 0.0, "high": 1.0}), data)
    assert refuted.status == "refuted"
    assert refuted.violations > 0
    relation = check_claim(Claim(
        "rel", "relation", "x", "correlates_with", "y",
        details={"expected_sign": "+"}), data)
    assert relation.status == "supported"
    wrong = check_claim(Claim(
        "rel2", "relation", "x", "correlates_with", "y",
        details={"expected_sign": "-"}), data)
    assert wrong.status == "refuted"
    assert check_claim(Claim(
        "unit", "unit", "x", "has_unit", "m"), data).status == "declared"


def test_claim_extractor_marks_units_ranges_and_target():
    claims = ClaimExtractor.from_source(_source(), sha256="a" * 64)
    kinds = {claim.kind for claim in claims}
    assert {"unit", "range", "role", "target"} <= kinds
    report = evaluate_claims(claims, {
        "x": np.linspace(0.0, 5.0, 20),
        "y": np.linspace(0.0, 10.0, 20),
        "z": np.linspace(0.0, 5.0, 20),
    })
    assert report.counts()["supported"] >= 3


def test_concept_graph_is_bounded_and_merges_units():
    graph = ConceptGraph(max_nodes=2, max_edges=2)
    source_graph = ConceptMapper.from_source(_source())
    with pytest.raises(ValueError):
        graph.merge(source_graph)
    second = ConceptMapper.from_source(_source())
    merged = ConceptGraph()
    merged.merge(second)
    merged.merge(ConceptMapper.from_source(_source(target="z", name="toy2")))
    assert merged.find("x")
    assert merged.node("unit:m")


def test_broker_reports_no_source_for_an_uncovered_need():
    broker, _, _ = _broker()
    result = broker.observe(ObservationNeed("toy", "missing", ("x",)))
    assert result.reports == []
    assert result.errors
