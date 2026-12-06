import numpy as np
import pytest

from nia.core import (
    Entity, Evidence, Law, Mechanism, Property, ValidityCondition,
)
from nia.core.network import MechanismNetwork
from nia.expression import Binary, Param, Unary, Var
from nia.memory import MemoryStore
from nia.research.agenda import ResearchAgenda, ResearchQuestion
from nia.research.execution import ResearchExecutor
from nia.uncertainty import Gaussian


def _law(name: str, inputs: list[str], output: str, coefficient: float) -> Law:
    expression = Binary("mul", Param("a"), Var(inputs[0]))
    for extra in inputs[1:]:
        expression = Binary("mul", expression, Var(extra))
    return Law(name, inputs, [output], {output: expression},
               {"a": Gaussian([coefficient], [[0.01]])})


def _mechanism(mid: str, inputs: list[str], output: str,
               coefficient: float = 2.0, law_name: str = "law",
               domain: str = "d", level: int = 0,
               derived_from: list[str] | None = None,
               unit_map: dict[str, str] | None = None) -> Mechanism:
    entities = [Entity(name) for name in [*inputs, output]]
    return Mechanism(
        id=mid, name=mid, domain=domain, entities=entities,
        laws=[_law(law_name, inputs, output, coefficient)],
        causal_edges=[(name, output) for name in inputs],
        validity_conditions=[ValidityCondition.in_range(inputs[0], 0.0, 10.0)],
        abstraction_level=level, derived_from=list(derived_from or []),
        unit_map=dict(unit_map or {}))


def test_limitations_and_counter_evidence_are_deduplicated_and_capped():
    mechanism = _mechanism("m", ["x"], "y")
    mechanism.add_limitation("same")
    mechanism.add_limitation("same")
    assert mechanism.limitations.count("same") == 1
    mechanism.add_counter_evidence("ev")
    mechanism.add_counter_evidence("ev")
    assert mechanism.counter_evidence.count("ev") == 1
    for index in range(250):
        mechanism.add_limitation(f"limitation {index}")
    assert len(mechanism.limitations) <= 200
    for index in range(250):
        mechanism.add_counter_evidence(f"evidence {index}")
    assert len(mechanism.counter_evidence) <= 200


def test_finite_on_validity_grid_rejects_a_nan_boundary():
    nan_law = Law("nan_law", ["x"], ["y"],
                  {"y": Unary("sqrt", Var("x"))}, {})
    nan_mechanism = Mechanism(
        id="nan", name="nan", domain="toy",
        entities=[Entity("x"), Entity("y")], laws=[nan_law],
        causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", -1.0, 1.0)])
    finite, detail = nan_mechanism.finite_on_validity_grid()
    assert not finite
    assert "not finite" in detail
    good = _mechanism("good", ["x"], "y")
    finite, detail = good.finite_on_validity_grid()
    assert finite
    assert "finite at" in detail


def test_mechanism_diff_reports_parameter_and_law_changes():
    left = _mechanism("left", ["x"], "y", coefficient=2.0)
    right = _mechanism("right", ["x"], "y", coefficient=3.0)
    diff = left.diff(right)
    assert diff.left == "left" and diff.right == "right"
    assert diff.changed_laws == ["law"]
    assert diff.parameter_changes["law.a"] == (2.0, 3.0)
    assert not diff.is_empty
    assert left.predict({"x": 1.0}).values["y"] == pytest.approx(2.0)
    assert right.predict({"x": 1.0}).values["y"] == pytest.approx(3.0)


def test_mechanism_merge_combines_connected_laws():
    first = _mechanism("first", ["x"], "y", coefficient=2.0,
                       law_name="first_law")
    second = _mechanism("second", ["y"], "z", coefficient=3.0,
                        law_name="second_law")
    merged = first.merge(second)
    assert merged.id == "first+second"
    assert merged.entity_names() == {"x", "y", "z"}
    assert merged.predict({"x": 2.0}).values["z"] == pytest.approx(12.0)
    assert merged.validate() == []


def test_mechanism_merge_accepts_equivalent_entity_properties():
    first = _mechanism("first", ["x"], "y", law_name="first_law")
    second = _mechanism("second", ["y"], "z", law_name="second_law")
    for mechanism in (first, second):
        shared = next(entity for entity in mechanism.entities
                      if entity.name == "y")
        shared.properties["mass"] = Property(
            "mass", "kg", Gaussian([1.0], [[0.1]]))
    merged = first.merge(second)
    assert merged.validate() == []
    shared = next(entity for entity in merged.entities
                  if entity.name == "y")
    assert "mass" in shared.properties


def test_mechanism_merge_rejects_conflicting_laws_and_outputs():
    first = _mechanism("first", ["x"], "y", coefficient=2.0)
    second = _mechanism("second", ["x"], "y", coefficient=3.0)
    with pytest.raises(ValueError, match="conflicting law"):
        first.merge(second)
    third = _mechanism("third", ["x"], "y", coefficient=2.0,
                       law_name="other_law")
    with pytest.raises(ValueError, match="output"):
        first.merge(third)


def test_mechanism_merge_rejects_conflicting_units():
    first = _mechanism(
        "first", ["x"], "y", unit_map={"x": "m", "y": "m", "a": "1"})
    second = _mechanism(
        "second", ["x"], "y", unit_map={"x": "m", "y": "m", "a": "s"})
    with pytest.raises(ValueError, match="conflicting units"):
        first.merge(second)


def test_memory_propagates_confidence_and_links_evidence():
    memory = MemoryStore()
    mechanism = _mechanism("m", ["x"], "y")
    memory.put_mechanism(mechanism, tier=3)
    evidence = Evidence(
        id="ev", source="test", description="support",
        data={"x": np.array([1.0])}, context={})
    memory.put_evidence(evidence)
    assert memory.propagate_confidence(
        "m", "ev", supports=True, amount=0.2) == pytest.approx(1.2)
    assert "m" in memory.neighbors("ev")
    assert memory.propagate_confidence(
        "m", "ev", supports=False, amount=0.5) == pytest.approx(0.7)


def test_network_propagates_confidence_to_dependents_with_decay():
    network = MechanismNetwork()
    parent = _mechanism("parent", ["x"], "y")
    child = _mechanism("child", ["y"], "z", derived_from=["parent"],
                       level=1)
    network.add(parent)
    network.add(child)
    memory = MemoryStore()
    memory.put_mechanism(parent, tier=3)
    memory.put_mechanism(child, tier=3)
    evidence = Evidence(
        id="ev", source="test", description="support",
        data={"x": np.array([1.0])}, context={})
    memory.put_evidence(evidence)
    updated = network.propagate_confidence(
        "parent", memory, "ev", supports=True, amount=0.2, decay=0.5)
    assert updated["parent"] == pytest.approx(1.2)
    assert updated["child"] == pytest.approx(1.1)


def test_agenda_and_executor_merge_connected_mechanisms():
    network = MechanismNetwork()
    first = _mechanism("first", ["x"], "y", law_name="first_law")
    second = _mechanism("second", ["y"], "z", law_name="second_law")
    network.add(first)
    network.add(second)
    questions = ResearchAgenda(network).questions()
    merge = [question for question in questions
             if question.kind == "merge_mechanisms"]
    assert merge
    assert merge[0].details["first"] == "first"
    assert merge[0].details["second"] == "second"

    memory = MemoryStore()
    memory.put_mechanism(first, tier=3)
    memory.put_mechanism(second, tier=3)
    executor = ResearchExecutor(network, memory)
    outcome = executor.execute(ResearchQuestion(
        "merge_mechanisms", "first|second", 0.35, "",
        {"first": "first", "second": "second"}))
    assert outcome.status == "completed"
    merged = network.get("first+second")
    assert merged.validate() == []
    evidence = memory.get_evidence(outcome.evidence_id)
    assert evidence.context["source"] == "mechanism_merge"
