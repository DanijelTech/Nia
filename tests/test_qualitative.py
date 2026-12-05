import numpy as np
import pytest

from nia.core import (
    Entity, Law, Mechanism, MechanismNetwork, QualitativeRelation,
    ValidityCondition,
)
from nia.discovery import (
    falsify_qualitative_against_data, induce_qualitative_mechanism,
    induce_qualitative_relations, monotonic_sign,
)
from nia.expression import Binary, Param, Var
from nia.uncertainty import Gaussian


def _data(n: int = 60, reverse: bool = False) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    x = np.linspace(1.0, 10.0, n)
    z = np.linspace(10.0, 1.0, n)
    y = 2.0 * x - 3.0 * z + rng.normal(0.0, 0.05, n)
    if reverse:
        y = -y
    return {"x": x, "z": z, "y": y}


def test_monotonic_sign_classifies_positive_negative_and_noise():
    x = np.linspace(0.0, 1.0, 50)
    assert monotonic_sign(x, 2.0 * x)[0] == "+"
    assert monotonic_sign(x, -2.0 * x)[0] == "-"
    assert monotonic_sign(x, np.zeros_like(x))[0] == "0"
    rng = np.random.default_rng(0)
    assert monotonic_sign(x, rng.normal(size=x.size))[0] == "?"
    with pytest.raises(ValueError):
        monotonic_sign(x, x[:-1])


def test_induce_qualitative_mechanism_round_trip_and_validation():
    data = _data()
    relations = induce_qualitative_relations(data, ["x", "z"], "y")
    signs = {relation.source: relation.sign for relation in relations}
    assert signs == {"x": "+", "z": "-"}
    mechanism = induce_qualitative_mechanism(
        data, ["x", "z"], "y", mechanism_id="qualitative_toy", domain="toy")
    assert mechanism is not None
    assert mechanism.laws == []
    assert mechanism.validate() == []
    assert {(relation.source, relation.sign)
            for relation in mechanism.qualitative_relations} == {
        ("x", "+"), ("z", "-")}
    restored = Mechanism.from_dict(mechanism.to_dict())
    assert len(restored.qualitative_relations) == 2
    assert restored.qualitative_relations[0].sign in {"+", "-"}


def test_qualitative_falsification_detects_reversed_sign():
    mechanism = induce_qualitative_mechanism(
        _data(), ["x", "z"], "y", mechanism_id="q", domain="toy")
    assert mechanism is not None
    passed = falsify_qualitative_against_data(mechanism, _data(), threshold=0.8)
    assert passed.passed
    failed = falsify_qualitative_against_data(
        mechanism, _data(reverse=True), threshold=0.8)
    assert not failed.passed
    assert failed.violations
    assert failed.to_dict()["violations"]


def test_qualitative_relations_require_matching_causal_edges():
    law = Law("law", ["x"], ["y"],
              {"y": Binary("mul", Param("a"), Var("x"))},
              {"a": Gaussian([2.0], [[0.01]])})
    mechanism = Mechanism(
        id="q", name="q", domain="toy",
        entities=[Entity("x"), Entity("y")], laws=[law],
        causal_edges=[],
        qualitative_relations=[QualitativeRelation("x", "y", "+", 0.9)])
    assert mechanism.validate()
    with pytest.raises(ValueError):
        QualitativeRelation("x", "x", "+")
    with pytest.raises(ValueError):
        QualitativeRelation("x", "y", "up")
    with pytest.raises(ValueError):
        QualitativeRelation("x", "y", "+", 1.5)


def _lawless_part(mid: str, sign: str) -> Mechanism:
    return Mechanism(
        id=mid, name=mid, domain="d",
        entities=[Entity("x"), Entity("y")],
        causal_edges=[("x", "y")],
        qualitative_relations=[QualitativeRelation("x", "y", sign, 0.9)])


def test_compose_preserves_relations_and_rejects_conflicting_signs():
    net = MechanismNetwork()
    net.add(_lawless_part("positive", "+"))
    net.add(_lawless_part("positive_again", "+"))
    composite = net.compose("both", "both", ["positive", "positive_again"])
    assert len(composite.qualitative_relations) == 1
    assert composite.qualitative_relations[0].sign == "+"

    conflicting = MechanismNetwork()
    conflicting.add(_lawless_part("positive", "+"))
    conflicting.add(_lawless_part("negative", "-"))
    with pytest.raises(ValueError):
        conflicting.compose("bad", "bad", ["positive", "negative"])


def test_abstract_filters_relations_to_surviving_edges():
    first = Law("first", ["x"], ["y"],
                {"y": Binary("mul", Param("a"), Var("x"))},
                {"a": Gaussian([2.0], [[0.01]])})
    second = Law("second", ["y"], ["z"],
                 {"z": Binary("mul", Param("b"), Var("y"))},
                 {"b": Gaussian([3.0], [[0.01]])})
    source = Mechanism(
        id="chain", name="chain", domain="d",
        entities=[Entity("x"), Entity("y"), Entity("z")],
        laws=[first, second],
        causal_edges=[("x", "y"), ("y", "z"), ("x", "z")],
        qualitative_relations=[
            QualitativeRelation("x", "y", "+", 0.9),
            QualitativeRelation("y", "z", "+", 0.9),
            QualitativeRelation("x", "z", "+", 0.9)])
    net = MechanismNetwork()
    net.add(source)
    abstracted = net.abstract("chain", ["x"], ["z"], new_id="chain_io")
    assert abstracted.qualitative_relations == [
        QualitativeRelation("x", "z", "+", 0.9)]
    assert abstracted.validate() == []


def test_compression_preserves_qualitative_relations():
    law = Law("law", ["x"], ["y"],
              {"y": Binary("mul", Param("a"), Var("x"))},
              {"a": Gaussian([2.0], [[0.01]])})
    mechanism = Mechanism(
        id="q", name="q", domain="d",
        entities=[Entity("x"), Entity("y"), Entity("ghost")], laws=[law],
        causal_edges=[("x", "y")],
        qualitative_relations=[QualitativeRelation("x", "y", "+", 0.9)],
        validity_conditions=[ValidityCondition.in_range("x", 1.0, 10.0),
                             ValidityCondition.positive("x")])
    net = MechanismNetwork()
    net.add(mechanism)
    result = net.compress_for_understanding("q")
    assert result.accepted
    compressed = net.get("q")
    assert compressed.qualitative_relations == [
        QualitativeRelation("x", "y", "+", 0.9)]
    assert compressed.validate() == []
