import numpy as np
import pytest

from nia.core import (
    Evidence, Mechanism, Entity, Law, Prediction, QualitativeRelation,
)
from nia.expression import Binary, Param, Var
from nia.memory import ForgettingPolicy, MemoryStore
from nia.uncertainty import Gaussian


def _mechanism(mid: str = "m") -> Mechanism:
    law = Law("l", ["x"], ["y"], {"y": Binary("mul", Param("a"), Var("x"))},
              {"a": Gaussian([2.0], [[0.01]])})
    return Mechanism(id=mid, name="linear law", domain="test",
                     entities=[Entity("x"), Entity("y")], laws=[law],
                     causal_edges=[("x", "y")], evidence_ids=["ev"])


def test_put_get_and_persistence(tmp_path):
    path = tmp_path / "memory.db"
    store = MemoryStore(path)
    store.put_mechanism(_mechanism(), tier=3, salience=1.5)
    store.put_evidence(Evidence("ev", "lab", "obs",
                                {"x": np.array([1.0]), "y": np.array([2.0])}))
    store.close()

    reopened = MemoryStore(path)
    mech = reopened.get_mechanism("m")
    assert mech.predict({"x": 3.0}).values["y"] == 6.0
    assert reopened.get_evidence("ev").n_observations == 1
    reopened.close()


def test_evidence_rejects_two_dimensional_columns():
    with pytest.raises(ValueError):
        Evidence("bad", "lab", "bad", {"x": np.ones((2, 2))})


def test_search_prefers_matching_name():
    store = MemoryStore()
    store.put("a", 3, "mechanism", "ideal gas pressure", {"text": "thermodynamics"})
    store.put("b", 3, "mechanism", "ohms law current", {"text": "electromagnetism"})
    hits = store.search("pressure thermodynamics", limit=1)
    assert hits[0].id == "a"
    assert store.get("a").access_count == 1


def test_promotion_and_capacity():
    store = MemoryStore()
    store.put_evidence(Evidence("e", "intervention", "obs",
                                {"x": np.array([1.0])},
                                context={"source": "intervention"}))
    for i, salience in enumerate([0.1, 0.5, 2.0]):
        store.put(f"i{i}", 3, "mechanism", f"item {i}", {"evidence_ids": ["e"]},
                  salience=salience)
    evicted = store.enforce_working_capacity(capacity=1, retain=True)
    assert len(evicted) == 2
    assert len(store.items_in_tier(3)) == 1
    assert len(store.items_in_tier(2)) == 2
    promoted = store.promote_supported(min_evidence=1, require_understanding=False)
    assert promoted


def test_promote_supported_rejects_refuted_or_counter_evidenced_mechanisms():
    store = MemoryStore()
    store.put_evidence(Evidence("e", "intervention", "obs",
                                {"x": np.array([1.0])},
                                context={"source": "intervention"}))
    base = {"evidence_ids": ["e"], "status": "active", "counter_evidence": []}
    store.put("ok", 3, "mechanism", "ok", {**base, "predictions": []})
    store.put("refuted", 3, "mechanism", "refuted", {
        **base, "predictions": [{"status": "refuted"}]})
    store.put("counter", 3, "mechanism", "counter", {
        **base, "counter_evidence": ["e2"], "predictions": []})
    promoted = store.promote_supported(min_evidence=1, require_understanding=False)
    assert promoted == ["ok"]
    assert store.get("ok").tier == 2
    assert store.get("refuted").tier == 3
    assert store.get("counter").tier == 3


def test_links_and_provenance_closure():
    store = MemoryStore()
    store.put("a", 3, "mechanism", "a", {})
    store.put("b", 4, "evidence", "b", {})
    store.put("c", 2, "mechanism", "c", {})
    store.link("a", "b", "supported_by")
    store.link("a", "c", "derived_from")
    assert store.provenance_closure("a") == {"a", "b", "c"}
    assert store.neighbors("a", relation="supported_by") == ["b"]


def test_deduplicate_keeps_highest_salience():
    store = MemoryStore()
    payload = {"k": 1}
    store.put("a", 2, "mechanism", "same", payload, salience=1.0)
    store.put("b", 2, "mechanism", "same", payload, salience=5.0)
    removed = store.deduplicate(tier=2)
    assert removed == ["a"]
    assert store.get("b").salience == 5.0
    with pytest.raises(KeyError):
        store.get("a")
    assert store.neighbors("b", relation="supersedes") == ["a"]


def test_promote_to_core_requires_salience_and_tier():
    store = MemoryStore()
    store.put_evidence(Evidence("e", "intervention", "obs",
                                {"x": np.array([1.0])},
                                context={"source": "intervention"}))
    store.put("low", 2, "mechanism", "low", {"evidence_ids": ["e"]}, salience=1.0)
    store.put("high", 2, "mechanism", "high", {
        "evidence_ids": ["e"],
        "predictions": [{"status": "supported"}]}, salience=3.0)
    store.put("working", 3, "mechanism", "working", {"evidence_ids": ["e"]}, salience=5.0)
    store.put("unevidenced", 2, "mechanism", "unevidenced", {}, salience=5.0)
    store.put("counter", 2, "mechanism", "counter",
              {"evidence_ids": ["e"], "counter_evidence": ["e2"]}, salience=5.0)
    with pytest.raises(ValueError):
        store.promote_to_core("low")
    with pytest.raises(ValueError):
        store.promote_to_core("working")
    with pytest.raises(ValueError):
        store.promote_to_core("unevidenced")
    with pytest.raises(ValueError):
        store.promote_to_core("counter")
    assert store.promote_to_core("high", require_understanding=False).tier == 1


def test_stats():
    store = MemoryStore()
    store.put("a", 1, "mechanism", "a", {})
    stats = store.stats()
    assert stats["total_items"] == 1
    assert stats["by_tier"]["core"] == 1


def _supported_mechanism(prediction_status: str = "supported") -> Mechanism:
    law = Law("l", ["x"], ["y"], {"y": Binary("mul", Param("a"), Var("x"))},
              {"a": Gaussian([2.0], [[0.01]])})
    return Mechanism(
        id="m", name="m", domain="test",
        entities=[Entity("x"), Entity("y")], laws=[law],
        causal_edges=[("x", "y")],
        evidence_ids=["ev1", "ev2", "ev3"],
        predictions=[Prediction("p", {"x": 1.0}, {"y": 2.0},
                                {"y": (1.5, 2.5)},
                                status=prediction_status,
                                supporting_evidence=["ev1"])])


def _put_evidence(store: MemoryStore, evidence_id: str) -> None:
    store.put_evidence(Evidence(
        evidence_id, "intervention", "obs", {"x": np.array([1.0])},
        context={"source": "intervention", "n_rows": 10}))


def test_summarize_and_forget_replaces_raw_evidence_with_a_summary():
    store = MemoryStore()
    store.put_mechanism(_supported_mechanism(), tier=3)
    for evidence_id in ("ev1", "ev2", "ev3"):
        _put_evidence(store, evidence_id)
    store.link("m", "ev2", "provenance")
    report = store.summarize_and_forget(
        ForgettingPolicy(keep_per_mechanism=1, vacuum=False))
    assert report.compacted_mechanisms == ["m"]
    assert report.kept == ["ev1"]
    assert set(report.removed) == {"ev2", "ev3"}
    assert report.summaries == ["summary_m"]
    summary = store.get_evidence("summary_m")
    assert summary.context["sources"] == ["intervention"]
    assert summary.context["n_rows"] == 20
    stored = store.get_mechanism("m")
    assert set(stored.evidence_ids) == {"ev1", "summary_m"}
    assert store.neighbors("m") == ["summary_m"]
    with pytest.raises(KeyError):
        store.get("ev2")
    assert store._has_understanding_support(stored.to_dict())


def test_summarize_and_forget_skips_refuted_mechanisms():
    store = MemoryStore()
    store.put_mechanism(_supported_mechanism("refuted"), tier=3)
    for evidence_id in ("ev1", "ev2", "ev3"):
        _put_evidence(store, evidence_id)
    report = store.summarize_and_forget(
        ForgettingPolicy(keep_per_mechanism=1, vacuum=False))
    assert not report.compacted_mechanisms
    assert not report.removed
    assert len(store.items_in_tier(4)) == 3


def test_summarize_and_forget_enforces_a_global_evidence_cap():
    store = MemoryStore()
    for index in range(3):
        _put_evidence(store, f"orphan{index}")
    report = store.summarize_and_forget(
        ForgettingPolicy(keep_per_mechanism=0, max_evidence_items=1,
                         vacuum=False))
    assert len(store.items_in_tier(4)) == 1
    assert len(report.removed) == 2
    assert report.bytes_after >= 0


def test_summarize_and_forget_compacts_a_qualitative_mechanism():
    store = MemoryStore()
    mechanism = Mechanism(
        id="qualitative", name="qualitative", domain="toy",
        entities=[Entity("x"), Entity("y")], laws=[],
        causal_edges=[("x", "y")],
        qualitative_relations=[QualitativeRelation("x", "y", "+", 0.9)],
        evidence_ids=["ev1", "ev2", "ev3"])
    store.put_mechanism(mechanism, tier=3)
    for evidence_id in ("ev1", "ev2", "ev3"):
        _put_evidence(store, evidence_id)
    report = store.summarize_and_forget(
        ForgettingPolicy(keep_per_mechanism=1, vacuum=False))
    assert report.compacted_mechanisms == ["qualitative"]
    stored = store.get_mechanism("qualitative")
    assert "summary_qualitative" in stored.evidence_ids
    assert len(stored.evidence_ids) == 2
    assert stored.qualitative_relations
