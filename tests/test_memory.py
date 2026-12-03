import numpy as np
import pytest

from nia.core import Evidence, Mechanism, Entity, Law
from nia.expression import Binary, Param, Var
from nia.memory import MemoryStore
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
    for i, salience in enumerate([0.1, 0.5, 2.0]):
        store.put(f"i{i}", 3, "mechanism", f"item {i}", {"evidence_ids": ["e"]},
                  salience=salience)
    evicted = store.enforce_working_capacity(capacity=1, retain=True)
    assert len(evicted) == 2
    assert len(store.items_in_tier(3)) == 1
    assert len(store.items_in_tier(2)) == 2
    promoted = store.promote_supported(min_evidence=1)
    assert promoted


def test_promote_supported_rejects_refuted_or_counter_evidenced_mechanisms():
    store = MemoryStore()
    base = {"evidence_ids": ["e"], "status": "active", "counter_evidence": []}
    store.put("ok", 3, "mechanism", "ok", {**base, "predictions": []})
    store.put("refuted", 3, "mechanism", "refuted", {
        **base, "predictions": [{"status": "refuted"}]})
    store.put("counter", 3, "mechanism", "counter", {
        **base, "counter_evidence": ["e2"], "predictions": []})
    promoted = store.promote_supported(min_evidence=1)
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
    store.put("low", 2, "mechanism", "low", {"evidence_ids": ["e"]}, salience=1.0)
    store.put("high", 2, "mechanism", "high", {"evidence_ids": ["e"]}, salience=3.0)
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
    assert store.promote_to_core("high").tier == 1


def test_stats():
    store = MemoryStore()
    store.put("a", 1, "mechanism", "a", {})
    stats = store.stats()
    assert stats["total_items"] == 1
    assert stats["by_tier"]["core"] == 1
