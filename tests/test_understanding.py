import numpy as np
import pytest

from nia.core import (
    Entity, Evidence, Law, Mechanism, Prediction, ValidityCondition,
)
from nia.expression import Binary, Param, Var
from nia.memory import MemoryStore
from nia.metacognition import UnderstandingGate
from nia.uncertainty import Gaussian


def _mechanism() -> Mechanism:
    law = Law(
        "l", ["x"], ["y"],
        {"y": Binary("mul", Param("a"), Var("x"))},
        {"a": Gaussian([2.0], [[0.01]])})
    return Mechanism(
        id="m", name="m", domain="test",
        entities=[Entity("x"), Entity("y")], laws=[law],
        causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 10.0)])


def _evidence(memory: MemoryStore, evidence_id: str, source: str,
              context: dict[str, object]) -> str:
    memory.put_evidence(Evidence(
        id=evidence_id, source=source, description=evidence_id,
        data={"x": np.array([1.0])}, context=dict(context)))
    return evidence_id


def _supported_prediction(evidence_id: str) -> Prediction:
    return Prediction(
        "p", {"x": 2.0}, {"y": 4.0}, {"y": (3.8, 4.2)},
        status="supported", supporting_evidence=[evidence_id])


def _understood_mechanism(memory: MemoryStore) -> Mechanism:
    mechanism = _mechanism()
    mechanism.evidence_ids = [
        _evidence(memory, "hyp", "research_loop",
                  {"source": "hypothesis_search",
                   "alternatives": ["a*x", "a*x+b"],
                   "posterior": [0.8, 0.2],
                   "selected": "a*x",
                   "rejected": ["a*x+b"]}),
        _evidence(memory, "int", "intervention", {
            "source": "intervention",
            "intervention": {"x": 2.0},
            "design": "do",
            "controlled": True,
            "simulated": False,
            "external": True,
            "observed": {"y": 4.0},
        }),
        _evidence(memory, "audit", "research_loop", {
            "source": "reasoning_trace",
            "steps": [
                {"name": "observe", "summary": "collected rows"},
                {"name": "hypothesize", "summary": "compared two laws"},
                {"name": "verify", "summary": "tested the selected law"},
            ],
            "assumptions": ["the law is linear"],
            "conclusion": "the selected law is supported",
            "failure_conditions": [{"kind": "boundary"}],
            "evidence_ids": ["hyp", "int"],
        }),
    ]
    mechanism.predictions.append(_supported_prediction("int"))
    return mechanism


def test_gate_requires_all_eight_steps():
    memory = MemoryStore()
    mechanism = _understood_mechanism(memory)
    assessment = UnderstandingGate(memory).assess(mechanism)
    assert assessment.status == "understood"
    assert assessment.understood
    assert assessment.missing == ()
    assert len(assessment.steps) == 8
    memory.close()


def test_prediction_only_is_not_understood():
    memory = MemoryStore()
    mechanism = _mechanism()
    _evidence(memory, "int", "intervention", {"source": "intervention"})
    mechanism.evidence_ids = ["int"]
    mechanism.predictions.append(_supported_prediction("int"))
    assessment = UnderstandingGate(memory).assess(mechanism)
    assert assessment.status == "not_understood"
    assert "hypothesis" in assessment.missing
    assert "reasoning_audit" in assessment.missing
    memory.close()


def test_refuted_mechanism_is_refuted():
    memory = MemoryStore()
    mechanism = _understood_mechanism(memory)
    mechanism.counter_evidence.append("counter")
    assessment = UnderstandingGate(memory).assess(mechanism)
    assert assessment.status == "refuted"
    assert not assessment.understood
    memory.close()


def test_strict_promotion_requires_the_gate():
    memory = MemoryStore()
    mechanism = _understood_mechanism(memory)
    memory.put_mechanism(mechanism, tier=3)
    assert memory.promote_supported(min_evidence=1) == ["m"]
    assert memory.get("m").tier == 2
    memory.close()


def test_prediction_only_is_not_promoted():
    memory = MemoryStore()
    mechanism = _mechanism()
    _evidence(memory, "int", "intervention", {"source": "intervention"})
    mechanism.evidence_ids = ["int"]
    mechanism.predictions.append(_supported_prediction("int"))
    memory.put_mechanism(mechanism, tier=3)
    assert memory.promote_supported(min_evidence=1) == []
    assert memory.get("m").tier == 3
    memory.close()


def test_core_promotion_requires_the_gate():
    memory = MemoryStore()
    mechanism = _mechanism()
    _evidence(memory, "int", "intervention", {"source": "intervention"})
    mechanism.evidence_ids = ["int"]
    mechanism.predictions.append(_supported_prediction("int"))
    memory.put_mechanism(mechanism, tier=2, salience=3.0)
    with pytest.raises(ValueError, match="understanding gate"):
        memory.promote_to_core("m")
    memory.close()


def test_core_promotion_of_an_understood_mechanism():
    memory = MemoryStore()
    mechanism = _understood_mechanism(memory)
    memory.put_mechanism(mechanism, tier=2, salience=3.0)
    assert memory.promote_to_core("m").tier == 1
    memory.close()


def _replace_evidence(mechanism: Mechanism, old: str, new: str) -> None:
    mechanism.evidence_ids = [new if item == old else item
                              for item in mechanism.evidence_ids]


def test_circular_confirmation_is_rejected():
    memory = MemoryStore()
    mechanism = _understood_mechanism(memory)
    _evidence(memory, "train", "web:table", {
        "environment": "train",
        "role": "training",
        "source_url": "https://example.org/data",
        "sha256": "abc",
    })
    mechanism.evidence_ids.append("train")
    mechanism.predictions[0].supporting_evidence = ["train"]
    assessment = UnderstandingGate(memory).assess(mechanism)
    assert assessment.status == "not_understood"
    assert "novel_prediction" in assessment.missing
    memory.close()


def test_apparent_intervention_is_rejected():
    memory = MemoryStore()
    mechanism = _understood_mechanism(memory)
    _evidence(memory, "fake", "intervention", {"source": "intervention"})
    _replace_evidence(mechanism, "int", "fake")
    mechanism.predictions[0].supporting_evidence = ["fake"]
    assessment = UnderstandingGate(memory).assess(mechanism)
    assert assessment.status == "not_understood"
    assert "novel_prediction" in assessment.missing
    assert "independent_test" in assessment.missing
    memory.close()


def test_formal_alternatives_are_rejected():
    memory = MemoryStore()
    mechanism = _understood_mechanism(memory)
    _evidence(memory, "formal", "research_loop", {
        "source": "hypothesis_search",
        "alternatives": ["a*x", "a*x+b"],
    })
    _replace_evidence(mechanism, "hyp", "formal")
    assessment = UnderstandingGate(memory).assess(mechanism)
    assert assessment.status == "not_understood"
    assert "hypothesis" in assessment.missing
    assert "alternatives" in assessment.missing
    memory.close()


def test_empty_reasoning_trace_is_rejected():
    memory = MemoryStore()
    mechanism = _understood_mechanism(memory)
    _evidence(memory, "empty", "research_loop", {
        "source": "reasoning_trace",
        "steps": [{"name": "observe"}],
        "assumptions": ["a"],
    })
    _replace_evidence(mechanism, "audit", "empty")
    assessment = UnderstandingGate(memory).assess(mechanism)
    assert assessment.status == "not_understood"
    assert "reasoning_audit" in assessment.missing
    memory.close()


def test_same_source_transfer_is_not_independent():
    memory = MemoryStore()
    mechanism = _understood_mechanism(memory)
    _evidence(memory, "verify", "synthetic:same_model", {
        "environment": "verify",
        "role": "test",
        "simulated": True,
        "independent_source": False,
    })
    _evidence(memory, "transfer", "research_loop", {
        "source": "transfer",
        "simulated": True,
        "independent_source": False,
        "sources": ["same_model"],
    })
    _replace_evidence(mechanism, "int", "verify")
    mechanism.evidence_ids.append("transfer")
    mechanism.predictions[0].supporting_evidence = ["verify"]
    assessment = UnderstandingGate(memory).assess(mechanism)
    assert assessment.status == "not_understood"
    assert "independent_test" in assessment.missing
    memory.close()
