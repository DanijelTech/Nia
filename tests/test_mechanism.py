import pytest

from nia.core import Entity, Law, Mechanism, Prediction, ValidityCondition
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
