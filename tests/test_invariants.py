import numpy as np
import pytest

from nia.core import (
    Entity, Invariant, Law, Mechanism, MechanismNetwork, Symmetry,
    ValidityCondition, discover_linear_invariants, discover_symmetries,
    invariant_residuals,
)
from nia.expression import Binary, Param, Var
from nia.uncertainty import Gaussian


def _symmetric() -> Mechanism:
    return Mechanism(
        id="symmetric", name="symmetric", domain="toy",
        entities=[Entity("x1"), Entity("x2"), Entity("y")],
        laws=[Law("sum", ["x1", "x2"], ["y"],
                  {"y": Binary("mul", Param("a"),
                               Binary("add", Var("x1"), Var("x2")))},
                  {"a": Gaussian([1.0], [[1e-9]])})],
        causal_edges=[("x1", "y"), ("x2", "y")],
        validity_conditions=[ValidityCondition.in_range("x1", 0.0, 10.0),
                             ValidityCondition.in_range("x2", 0.0, 10.0)])


def _asymmetric() -> Mechanism:
    return Mechanism(
        id="asymmetric", name="asymmetric", domain="toy",
        entities=[Entity("x1"), Entity("x2"), Entity("y")],
        laws=[Law("first", ["x1", "x2"], ["y"],
                  {"y": Binary("mul", Param("a"), Var("x1"))},
                  {"a": Gaussian([1.0], [[1e-9]])})],
        causal_edges=[("x1", "y")],
        validity_conditions=[ValidityCondition.in_range("x1", 0.0, 10.0),
                             ValidityCondition.in_range("x2", 0.0, 10.0)])


def test_discover_linear_invariant_sum():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 5.0, 100)
    y = 10.0 - x + rng.normal(0.0, 1e-4, x.size)
    invariants = discover_linear_invariants(
        {"x": x, "y": y}, tolerance=1e-3)
    assert invariants
    invariant = invariants[0]
    assert invariant.variables == {"x", "y"}
    assert invariant.target == pytest.approx(10.0, abs=1e-2)
    assert all(invariant.check({"x": float(a), "y": float(b)})
               for a, b in zip(x[:5], y[:5]))
    residuals = invariant_residuals(invariant, {"x": x, "y": y})
    assert float(np.max(np.abs(residuals))) < 1e-2
    restored = Invariant.from_dict(invariant.to_dict())
    assert restored.target == invariant.target


def test_discover_three_variable_invariant():
    rng = np.random.default_rng(1)
    x = rng.uniform(0.0, 5.0, 120)
    y = rng.uniform(0.0, 5.0, 120)
    z = 5.0 - x - y + rng.normal(0.0, 1e-5, x.size)
    invariants = discover_linear_invariants(
        {"x": x, "y": y, "z": z}, tolerance=1e-4)
    assert any(invariant.variables == {"x", "y", "z"}
               for invariant in invariants)


def test_single_column_constant_is_not_reported_as_a_multi_variable_invariant():
    rng = np.random.default_rng(2)
    x = np.full(50, 3.0)
    y = rng.normal(size=50)
    invariants = discover_linear_invariants(
        {"x": x, "y": y}, tolerance=1e-6, min_columns=2)
    assert all(len(invariant.variables) >= 2 for invariant in invariants)


def test_discover_symmetries_and_check_them():
    rng = np.random.default_rng(3)
    x1 = rng.uniform(0.0, 5.0, 40)
    x2 = rng.uniform(0.0, 5.0, 40)
    data = {"x1": x1, "x2": x2}
    symmetries = discover_symmetries(_symmetric(), data, tolerance=1e-6)
    assert len(symmetries) == 1
    symmetry = symmetries[0]
    assert {symmetry.left, symmetry.right} == {"x1", "x2"}
    assert symmetry.check(_symmetric(), {"x1": 2.0, "x2": 3.0})
    assert discover_symmetries(_asymmetric(), data, tolerance=1e-6) == []


def test_mechanism_serializes_invariants_and_symmetries():
    rng = np.random.default_rng(4)
    x1 = rng.uniform(0.0, 5.0, 30)
    x2 = rng.uniform(0.0, 5.0, 30)
    mechanism = _symmetric()
    mechanism.invariants = discover_linear_invariants(
        {"x1": x1, "x2": x2, "y": x1 + x2}, tolerance=1e-6)
    mechanism.symmetries = discover_symmetries(
        mechanism, {"x1": x1, "x2": x2}, tolerance=1e-6)
    assert mechanism.validate() == []
    restored = Mechanism.from_dict(mechanism.to_dict())
    assert len(restored.invariants) == len(mechanism.invariants)
    assert len(restored.symmetries) == len(mechanism.symmetries)
    assert restored.validate() == []


def test_invariant_with_unknown_variable_is_rejected():
    mechanism = _symmetric()
    mechanism.invariants = [Invariant(
        "bad", "bad", Var("unknown"), 0.0)]
    assert mechanism.validate()


def test_compose_preserves_invariants_and_symmetries():
    first = _symmetric()
    second = Mechanism(
        id="second", name="second", domain="toy",
        entities=[Entity("x3"), Entity("z")],
        laws=[Law("double", ["x3"], ["z"],
                  {"z": Binary("mul", Param("b"), Var("x3"))},
                  {"b": Gaussian([2.0], [[1e-9]])})],
        causal_edges=[("x3", "z")],
        validity_conditions=[ValidityCondition.in_range("x3", 0.0, 5.0)])
    first.invariants = [Invariant("i1", "sum", Var("x1"), 1.0)]
    first.symmetries = [Symmetry("s1", "x1", "x2")]
    network = MechanismNetwork()
    network.add(first)
    network.add(second)
    composite = network.compose("both", "both", ["symmetric", "second"])
    assert composite.invariants
    assert composite.symmetries
    abstracted = network.abstract("both", ["x1", "x3"], ["z"], new_id="io")
    assert abstracted.validate() == []
