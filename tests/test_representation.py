import numpy as np
import pytest

from nia.core import Entity, Law, Mechanism, ValidityCondition
from nia.core.network import MechanismNetwork
from nia.expression import Binary, Param, Var
from nia.memory import MemoryStore
from nia.metacognition import (
    RepresentationAttempt, SelfModel, build_derived_data,
    diagnose_representation, representation_profile, rewrite_to_original,
    route_gap,
)
from nia.research.agenda import ResearchAgenda, ResearchQuestion
from nia.research.execution import ResearchExecutor
from nia.uncertainty import Gaussian


def _linear(coefficient: float = 0.5) -> Mechanism:
    return Mechanism(
        id="linear", name="linear", domain="toy",
        entities=[Entity("x"), Entity("y")],
        laws=[Law("linear", ["x"], ["y"],
                  {"y": Binary("mul", Param("a"), Var("x"))},
                  {"a": Gaussian([coefficient], [[1e-9]])},
                  form="linear_law")],
        causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 3.0)])


class _QuadraticAdapter:
    can_intervene = True
    is_external = False

    def run(self, point):
        return {"y": float(point["x"]) ** 2}

    def observe(self, n, rng=None):
        x = np.linspace(0.0, 3.0, n)
        return {"x": x, "y": x ** 2}


def test_diagnose_representation_adequate():
    data = {"x": np.linspace(0.0, 3.0, 80), "y": 2.0 * np.linspace(0.0, 3.0, 80)}
    diagnosis = diagnose_representation(
        data, "y", attempts=[RepresentationAttempt(
            "linear", True, 0.99, form="linear_law")])
    assert diagnosis.status == "adequate"
    assert diagnosis.changes == []


def test_diagnose_representation_insufficient_for_quadratic_target():
    x = np.linspace(0.0, 3.0, 80)
    data = {"x": x, "y": x ** 2}
    diagnosis = diagnose_representation(
        data, "y", attempts=[RepresentationAttempt(
            "linear", False, 0.2, form="linear_law")])
    assert diagnosis.status == "insufficient"
    kinds = {change.kind for change in diagnosis.changes}
    assert "add_nonlinear_terms" in kinds
    assert "increase_parameters" in kinds
    assert "try_alternative_operator" in kinds
    profile = representation_profile(diagnosis.changes)
    assert profile["max_params"] == 4
    assert profile["include_trig"]


def test_build_derived_data_and_rewrite_to_original():
    x = np.linspace(1.0, 2.0, 10)
    z = np.linspace(2.0, 3.0, 10)
    changes = diagnose_representation(
        {"x": x, "z": z, "y": x * z}, "y",
        attempts=[RepresentationAttempt("linear", False, 0.1)]).changes
    variables, derived = build_derived_data({"x": x, "z": z}, "y", ["x", "z"], changes)
    assert "x*z" in variables
    assert "x^2" in variables
    assert "x*z" in derived and "x^2" in derived
    expression = rewrite_to_original(
        Binary("add", Var("x*z"), Var("x^2")), derived)
    assert expression.variables() == {"x", "z"}


def test_no_attempt_is_ambiguous():
    data = {"x": np.linspace(0.0, 3.0, 20), "y": np.linspace(0.0, 3.0, 20)}
    diagnosis = diagnose_representation(data, "y")
    assert diagnosis.status == "ambiguous"
    assert diagnosis.changes[0].kind == "run_operator_sweep"


def test_gap_router_maps_representation_gap_to_change_question():
    action = route_gap({
        "kind": "representation_gap", "target": "m",
        "reason": "grammar too small"})
    assert action.action == "change_representation"
    question = action.to_question()
    assert isinstance(question, ResearchQuestion)
    assert question.kind == "change_representation"
    assert question.details["gap"]["kind"] == "representation_gap"


def test_self_model_and_agenda_surface_a_representation_gap():
    network = MechanismNetwork()
    mechanism = _linear()
    network.add(mechanism)
    memory = MemoryStore()
    memory.put(
        "representation_gap:linear", 3, "representation_gap", "linear",
        {"kind": "representation_gap", "target": "linear",
         "reason": "grammar too small"})
    model = SelfModel()
    model.update(network, memory)
    assert any(gap["kind"] == "representation_gap" for gap in model.gaps())
    questions = ResearchAgenda(
        network, memory=memory, self_model=model).questions()
    assert any(question.kind == "change_representation"
               for question in questions)


def test_executor_changes_representation_and_records_evidence():
    network = MechanismNetwork()
    mechanism = _linear(0.5)
    network.add(mechanism)
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    executor = ResearchExecutor(network, memory, _QuadraticAdapter())
    outcome = executor.execute(ResearchQuestion(
        "change_representation", "linear", 0.9, "",
        {"gap": {"kind": "representation_gap", "target": "linear"}}))
    assert outcome.status == "completed"
    changed = network.get("linear")
    assert changed.revision == 2
    assert changed.laws
    assert changed.predict({"x": 2.0}).values["y"] == pytest.approx(4.0, rel=0.05)
    assert outcome.evidence_id is not None
    evidence = memory.get_evidence(outcome.evidence_id)
    assert evidence.context["source"] == "representation_change"
    assert outcome.details["quality_after"] > outcome.details["quality_before"]


def test_executor_blocks_representation_change_without_adapter():
    network = MechanismNetwork()
    network.add(_linear())
    memory = MemoryStore()
    executor = ResearchExecutor(network, memory, adapter=None)
    outcome = executor.execute(ResearchQuestion(
        "change_representation", "linear", 0.9, ""))
    assert outcome.status == "blocked"
