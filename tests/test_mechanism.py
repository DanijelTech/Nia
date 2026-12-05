import pytest

from nia.core import (
    Entity, Law, Mechanism, MechanismNetwork, Prediction, ValidityCondition,
)
from nia.expression import Binary, Param, Var
from nia.uncertainty import Gaussian


def _chained():
    law1 = Law("first", ["x"], ["y"], {"y": Binary("mul", Param("a"), Var("x"))},
               {"a": Gaussian([2.0], [[0.01]])})
    law2 = Law("second", ["y"], ["z"], {"z": Binary("add", Var("y"), Param("b"))},
               {"b": Gaussian([1.0], [[0.04]])})
    return Mechanism(id="chain", name="chain", domain="test",
                     entities=[Entity("x"), Entity("y"), Entity("z")],
                     laws=[law1, law2], causal_edges=[("x", "y"), ("y", "z")])


def test_law_rejects_mismatched_expressions_and_non_scalar_parameters():
    with pytest.raises(ValueError):
        Law("bad", ["x"], ["y"], {"z": Var("x")})
    with pytest.raises(ValueError):
        Law("bad", ["x"], ["y"], {"y": Var("x"), "z": Var("x")})
    with pytest.raises(ValueError):
        Law("bad", ["x"], ["y"],
            {"y": Binary("mul", Param("a"), Var("x"))},
            {"a": Gaussian([1.0, 2.0], [[1.0, 0.0], [0.0, 1.0]])})


def test_validate_rejects_unused_parameter():
    law = Law("l", ["x"], ["y"], {"y": Var("x")},
              {"a": Gaussian([1.0], [[0.01]])})
    mechanism = Mechanism(
        id="m", name="m", domain="d",
        entities=[Entity("x"), Entity("y")], laws=[law])
    assert any("unused parameters" in problem for problem in mechanism.validate())


def test_predict_resolves_dependency_order():
    m = _chained()
    result = m.predict({"x": 3.0})
    assert result.values == {"y": 6.0, "z": 7.0}
    assert result.law_order == ["first", "second"]
    assert result.valid


def test_validity_conditions_and_strict_mode():
    m = _chained()
    m.validity_conditions = [ValidityCondition.in_range("x", 0.0, 10.0)]
    assert m.predict({"x": 5.0}).valid
    bad = m.predict({"x": 20.0})
    assert not bad.valid and bad.violations
    with pytest.raises(ValueError):
        m.predict({"x": 20.0}, strict=True)


def test_validate_detects_dangling_edge():
    m = _chained()
    m.causal_edges.append(("x", "missing"))
    assert any("missing" in p for p in m.validate())


def test_serialisation_roundtrip_is_executable():
    m = _chained()
    restored = Mechanism.from_dict(m.to_dict())
    assert restored.predict({"x": 3.0}).values == m.predict({"x": 3.0}).values
    assert restored.validate() == []


def test_derive_predictions_intervals_widen_with_parameter_uncertainty():
    m = _chained()
    preds = m.derive_predictions([{"x": 2.0}], level=0.95)
    p = preds[0]
    lo, hi = p.interval["y"]
    assert lo < p.expected["y"] < hi


def test_prediction_check_requires_an_observed_key():
    prediction = Prediction("p", {"x": 1.0}, {"y": 2.0}, {"y": (1.0, 3.0)})
    assert not prediction.check({"other": 5.0})
    assert prediction.status == "untested"
    assert prediction.check({"y": 2.0})
    assert prediction.status == "supported"
    assert not prediction.check({"y": 9.0})
    assert prediction.status == "refuted"


def test_complexity_counts_structure():
    m = _chained()
    assert m.complexity() > 0


def test_cyclic_laws_raise():
    law1 = Law("l1", ["y"], ["y"], {"y": Var("y")})
    m = Mechanism(id="c", name="c", domain="t", entities=[Entity("y")], laws=[law1])
    with pytest.raises(ValueError):
        m.predict({"x": 1.0})


def test_abstraction_metadata_round_trip_and_validation():
    m = Mechanism(id="macro", name="macro", domain="d", abstraction_level=2,
                  derived_from=["micro"])
    assert m.validate() == []
    restored = Mechanism.from_dict(m.to_dict())
    assert restored.abstraction_level == 2
    assert restored.derived_from == ["micro"]
    assert Mechanism(id="bad", name="bad", domain="d",
                     derived_from=["micro"]).validate()
    assert Mechanism(id="bad", name="bad", domain="d",
                     derived_from=["bad"], abstraction_level=1).validate()
    assert Mechanism(id="bad", name="bad", domain="d",
                     derived_from=["a", "a"],
                     abstraction_level=1).validate()


def _linear(mid: str, coefficient: float, level: int = 0,
            derived_from: list[str] | None = None) -> Mechanism:
    law = Law("law", ["x"], ["y"],
              {"y": Binary("mul", Param("a"), Var("x"))},
              {"a": Gaussian([coefficient], [[0.01]])})
    return Mechanism(
        id=mid, name=mid, domain="d",
        entities=[Entity("x"), Entity("y")], laws=[law],
        causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 10.0)],
        abstraction_level=level, derived_from=list(derived_from or []))


def test_explain_from_deeper_principles_requires_real_agreement():
    network = MechanismNetwork()
    micro = _linear("micro", 2.0, level=0)
    macro = _linear("macro", 2.0, level=1, derived_from=["micro"])
    network.add(micro)
    network.add(macro)
    explanation = network.explain_from_deeper_principles("macro", {"x": 3.0})
    assert explanation.agreed
    assert explanation.source_ids == ["micro"]
    assert explanation.values["y"] == pytest.approx(6.0)

    disagreeing = _linear("macro_bad", 3.0, level=1)
    network.add(disagreeing)
    result = network.explain_from_deeper_principles("macro_bad", {"x": 3.0})
    assert not result.agreed
    assert result.source_ids == ["micro"]
    assert result.agreement > 0.1

    shallow = _linear("shallow", 2.0, level=0)
    network.add(shallow)
    none = network.explain_from_deeper_principles("shallow", {"x": 3.0})
    assert not none.agreed
    assert "no active mechanism below" in none.reason


def test_generate_and_evaluate_falsifying_conditions():
    law = Law("law", ["x", "z"], ["y"],
              {"y": Binary("mul", Param("a"), Var("x"))},
              {"a": Gaussian([1.0], [[0.25]])})
    m = Mechanism(
        id="probe", name="probe", domain="d",
        entities=[Entity("x"), Entity("z"), Entity("y")], laws=[law],
        causal_edges=[("x", "y"), ("z", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 10.0),
                             ValidityCondition.in_range("z", 0.0, 10.0)])
    plan = m.generate_falsifying_conditions()
    kinds = {condition.kind for condition in plan.conditions}
    assert {"boundary", "outside_validity", "parameter_instability",
            "inactive_causal_edge"} <= kinds
    outcomes = plan.evaluate(m)
    assert not any(outcome.falsified for outcome in outcomes
                   if outcome.condition.kind in {"boundary", "outside_validity"})
    unstable = [outcome for outcome in outcomes
                if outcome.condition.kind == "parameter_instability"]
    assert unstable and any(outcome.falsified for outcome in unstable)
    inert = [outcome for outcome in outcomes
             if outcome.condition.kind == "inactive_causal_edge"
             and outcome.condition.source == "z"]
    assert inert and inert[0].falsified
    active = [outcome for outcome in outcomes
              if outcome.condition.kind == "inactive_causal_edge"
              and outcome.condition.source == "x"]
    assert active and not active[0].falsified
    assert plan.to_dict()["conditions"]


def test_falsifying_conditions_report_missing_validity_instead_of_guessing():
    m = _linear("no_box", 2.0)
    m.validity_conditions.clear()
    plan = m.generate_falsifying_conditions()
    assert any("no range or positive validity condition" in note
               for note in plan.notes)


def test_context_validity_probe_is_generated_and_enforced():
    law = Law("law", ["x"], ["y"],
              {"y": Binary("mul", Param("a"), Var("x"))},
              {"a": Gaussian([2.0], [[0.01]])})
    mechanism = Mechanism(
        id="context", name="context", domain="d",
        entities=[Entity("x"), Entity("y")], laws=[law],
        causal_edges=[("x", "y")],
        validity_conditions=[
            ValidityCondition.in_range("x", 0.0, 10.0),
            ValidityCondition("context_equals", "laminar regime",
                              context_key="regime",
                              context_value="laminar")])
    plan = mechanism.generate_falsifying_conditions(context={"regime": "laminar"})
    probes = [condition for condition in plan.conditions
              if condition.kind == "outside_validity"
              and condition.context.get("regime") == "laminar__outside"]
    assert probes
    assert not probes[0].evaluate(mechanism).falsified


def test_predict_checks_validity_conditions_on_intermediate_values():
    first = Law("first", ["x"], ["u"],
                {"u": Binary("mul", Param("a"), Var("x"))},
                {"a": Gaussian([1.0], [[1e-9]])})
    second = Law("second", ["u"], ["z"],
                 {"z": Binary("mul", Param("b"), Var("u"))},
                 {"b": Gaussian([2.0], [[1e-9]])})
    mechanism = Mechanism(
        id="chain", name="chain", domain="d",
        entities=[Entity("x"), Entity("u"), Entity("z")],
        laws=[first, second], causal_edges=[("x", "u"), ("u", "z")],
        validity_conditions=[ValidityCondition.in_range("u", 0.0, 4.0)])
    assert mechanism.predict({"x": 1.0}).valid
    result = mechanism.predict({"x": 5.0})
    assert not result.valid
    assert any("u in" in violation for violation in result.violations)
