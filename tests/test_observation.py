import hashlib

import numpy as np
import pytest

from nia.core.mechanism import Entity, Law, Mechanism, ValidityCondition
from nia.core.network import MechanismNetwork
from nia.data import (
    ColumnSpec, Dataset, DatasetSchema, RemoteSource, SourceRegistry,
    load_dataset,
)
from nia.expression import Binary, Const, Param, Var
from nia.memory import MemoryStore
from nia.metacognition import SelfModel
from nia.observation import ObservationPipeline, ObservationSource
from nia.uncertainty import Gaussian


def _trees_mechanism(dataset: Dataset, factor: float = 1.0) -> Mechanism:
    girth = dataset.column("Girth")
    volume = dataset.column("Volume")
    coefficient = float(np.sum(volume * girth ** 2) / np.sum(girth ** 4)) * factor
    law = Law(
        "volume_law", ["Girth"], ["Volume"],
        {"Volume": Binary("mul", Param("a"),
                          Binary("pow", Var("Girth"), Const(2.0)))},
        {"a": Gaussian([coefficient], [[1e-12]])},
        form="power_law")
    return Mechanism(
        id="trees_law", name="trees law", domain="forestry",
        entities=[Entity("Girth"), Entity("Volume")], laws=[law],
        causal_edges=[("Girth", "Volume")],
        validity_conditions=[ValidityCondition.in_range(
            "Girth", float(np.min(girth)), float(np.max(girth)))])


def test_observation_source_requires_licence_citation_and_sha256():
    with pytest.raises(ValueError):
        ObservationSource(name="x", license="", citation="c",
                          sha256="0" * 64, fetched_at="now",
                          content_type="text/csv")
    with pytest.raises(ValueError):
        ObservationSource(name="x", license="l", citation="c",
                          sha256="abc", fetched_at="now",
                          content_type="text/csv")
    dataset = load_dataset("trees")
    source = ObservationSource.from_dataset(
        dataset, name="trees", license="CC0", citation="bundled trees")
    assert len(source.sha256) == 64
    assert source.content_type == "application/vnd.nia.dataset"
    assert source.to_dict()["citation"] == "bundled trees"


def test_observation_supports_existing_mechanism_with_bounded_evidence():
    dataset = load_dataset("trees")
    source = ObservationSource.from_dataset(
        dataset, name="trees", license="CC0", citation="bundled trees")
    network = MechanismNetwork()
    mechanism = _trees_mechanism(dataset)
    network.add(mechanism)
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    pipeline = ObservationPipeline(network, memory, max_rows=8)
    report = pipeline.observe_dataset(dataset, source)
    assert report.rows_observed == dataset.n_rows
    assert report.rows_archived <= 8
    assert any(finding.kind == "supports" for finding in report.findings)
    assert mechanism.evidence_ids
    evidence = memory.get_evidence(report.evidence_ids[0])
    assert evidence.n_observations <= 8
    assert evidence.source == "observation:trees"
    assert evidence.context["observation"]["sha256"] == source.sha256


def test_observation_contradicts_and_requests_repair():
    dataset = load_dataset("trees")
    source = ObservationSource.from_dataset(
        dataset, name="trees", license="CC0", citation="bundled trees")
    network = MechanismNetwork()
    mechanism = _trees_mechanism(dataset, factor=3.0)
    network.add(mechanism)
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    pipeline = ObservationPipeline(network, memory, max_rows=8)
    report = pipeline.observe_dataset(dataset, source)
    contradictions = [finding for finding in report.findings
                      if finding.kind == "contradicts"]
    assert contradictions
    assert contradictions[0].question is not None
    assert contradictions[0].question.kind == "repair"
    assert mechanism.counter_evidence
    assert report.rows_archived <= 8


def test_observation_induces_and_installs_a_new_mechanism():
    dataset = load_dataset("trees")
    source = ObservationSource.from_dataset(
        dataset, name="trees", license="CC0", citation="bundled trees")
    network = MechanismNetwork()
    memory = MemoryStore()
    pipeline = ObservationPipeline(network, memory, max_rows=8, min_rows=20)
    report = pipeline.observe_dataset(dataset, source)
    new = [finding for finding in report.findings
           if finding.kind == "new_mechanism"]
    assert new
    assert new[0].mechanism_id is not None
    assert new[0].mechanism_id in network
    assert new[0].question is not None
    assert new[0].question.kind == "derive_predictions"
    assert memory.get_mechanism(new[0].mechanism_id).id == new[0].mechanism_id
    for evidence_id in report.evidence_ids:
        evidence = memory.get_evidence(evidence_id)
        assert evidence.n_observations <= 8


def test_observation_induces_qualitative_mechanism_when_quantitative_fails():
    dataset = load_dataset("airfoil")
    source = ObservationSource.from_dataset(
        dataset, name="airfoil", license="CC0", citation="bundled airfoil")
    network = MechanismNetwork()
    memory = MemoryStore()
    pipeline = ObservationPipeline(network, memory, max_rows=8, min_rows=20)
    report = pipeline.observe_dataset(dataset, source)
    qualitative = [finding for finding in report.findings
                   if finding.kind == "new_mechanism"
                   and finding.details.get("qualitative")]
    assert qualitative
    mechanism = network.get(qualitative[0].mechanism_id)
    assert mechanism.laws == []
    assert mechanism.qualitative_relations
    assert qualitative[0].question is not None
    assert qualitative[0].question.kind == "quantify_mechanism"
    for evidence_id in report.evidence_ids:
        evidence = memory.get_evidence(evidence_id)
        assert evidence.n_observations <= 8


def test_observation_records_unexplained_noise_as_a_metacognitive_gap():
    rng = np.random.default_rng(0)
    rows = 40
    dataset = Dataset(
        name="noise",
        schema=DatasetSchema(
            name="noise",
            columns=[ColumnSpec("x1", "m", role="input"),
                     ColumnSpec("x2", "m", role="input"),
                     ColumnSpec("y", "m", role="target")],
            target="y", source="noise", license="CC0",
            citation="synthetic noise for the unexplained path"),
        data={"x1": rng.normal(size=rows), "x2": rng.normal(size=rows),
              "y": rng.normal(size=rows)},
        provenance="synthetic:noise")
    source = ObservationSource.from_dataset(
        dataset, name="noise", license="CC0", citation="synthetic noise")
    network = MechanismNetwork()
    memory = MemoryStore()
    pipeline = ObservationPipeline(network, memory, max_rows=8, min_rows=20)
    report = pipeline.observe_dataset(dataset, source)
    assert any(finding.kind == "unexplained" for finding in report.findings)
    assert len(network) == 0
    gap = memory.get("observation_gap:noise")
    assert gap.kind == "observation_gap"
    model = SelfModel()
    model.update(network, memory)
    assert any(gap["kind"] == "unexplained_observation"
               for gap in model.gaps())
    for evidence_id in report.evidence_ids:
        evidence = memory.get_evidence(evidence_id)
        assert evidence.n_observations <= 8


class _CsvTransport:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.calls = 0

    def fetch(self, url, timeout_seconds, max_bytes):
        self.calls += 1
        assert len(self.body) <= max_bytes
        return url, {"content-type": "text/csv"}, self.body


def test_observation_source_uses_the_allowlisted_registry_and_snapshot_hash():
    schema = DatasetSchema(
        name="toy",
        columns=[ColumnSpec("x", "m", role="input", minimum=0.0, maximum=100.0),
                 ColumnSpec("y", "m", role="target")],
        target="y", source="toy", license="CC0", citation="toy source")
    source = RemoteSource(
        name="toy", url="https://example.org/toy.csv", schema=schema,
        license="CC0", citation="toy source")
    body = "x,y\n" + "\n".join(f"{i},{2 * i}" for i in range(30)) + "\n"
    transport = _CsvTransport(body.encode("utf-8"))
    registry = SourceRegistry([source])
    network = MechanismNetwork()
    memory = MemoryStore()
    pipeline = ObservationPipeline(network, memory, max_rows=8, min_rows=20)
    report = pipeline.observe_source(registry, "toy", transport=transport)
    assert report.source.sha256 == hashlib.sha256(body.encode("utf-8")).hexdigest()
    assert report.source.license == "CC0"
    assert report.rows_observed == 30
    assert report.rows_archived <= 8
    assert any(finding.kind in {"new_mechanism", "unexplained"}
               for finding in report.findings)
    assert transport.calls == 1


def test_observation_batch_isolates_a_failing_source():
    schema = DatasetSchema(
        name="toy",
        columns=[ColumnSpec("x", "m", role="input"),
                 ColumnSpec("y", "m", role="target")],
        target="y", source="toy", license="CC0", citation="toy source")
    good = RemoteSource(name="good", url="https://example.org/good.csv",
                        schema=schema, license="CC0", citation="toy source")
    bad = RemoteSource(name="bad", url="https://example.org/bad.csv",
                       schema=schema, license="CC0", citation="toy source")
    body = "x,y\n" + "\n".join(f"{i},{2 * i}" for i in range(30)) + "\n"
    transport = _CsvTransport(body.encode("utf-8"))
    registry = SourceRegistry([good, bad])
    network = MechanismNetwork()
    memory = MemoryStore()
    pipeline = ObservationPipeline(network, memory, max_rows=8, min_rows=20)

    class _FailSecondTransport:
        def fetch(self, url, timeout_seconds, max_bytes):
            if url.endswith("bad.csv"):
                raise OSError("unavailable")
            return transport.fetch(url, timeout_seconds, max_bytes)

    batch = pipeline.observe_registry(
        registry, ["good", "bad"], transport=_FailSecondTransport())
    assert len(batch.reports) == 1
    assert batch.errors and batch.errors[0]["source"] == "bad"
    assert batch.reports[0].source.name == "good"
