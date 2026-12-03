import json

import pytest

from nia.core import (
    Entity, Law, Mechanism, MechanismNetwork, ValidityCondition,
)
from nia.core.compression import compress_mechanism
from nia.expression import Binary, Expr, Param, Var
from nia.uncertainty import Distribution, Gaussian


def _mechanism(expression: Expr, params: dict[str, Distribution],
               unit_map: dict[str, str] | None = None) -> Mechanism:
    law = Law("law", ["x"], ["y"], {"y": expression}, params)
    return Mechanism(
        id="m", name="m", domain="d",
        entities=[Entity("x"), Entity("y")], laws=[law],
        causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 10.0)],
        evidence_ids=["ev"],
        unit_map=unit_map or {},
    )


def test_multiplicative_neutral_parameter_is_removed():
    mechanism = _mechanism(
        Binary("mul", Param("a"), Var("x")),
        {"a": Gaussian([1.0], [[0.01]])})
    result = mechanism.compressed()
    assert result.accepted
    assert result.removed_parameters == ["law.a"]
    assert result.compressed_complexity < result.original_complexity
    compressed = result.mechanism
    assert compressed.laws[0].params == {}
    assert compressed.predict({"x": 3.0}).values["y"] == pytest.approx(3.0)
    assert compressed.evidence_ids == ["ev"]
    json.dumps(result.to_dict())


def test_additive_neutral_parameter_is_removed():
    mechanism = _mechanism(
        Binary("add", Var("x"), Param("b")),
        {"b": Gaussian([0.0], [[0.01]])})
    result = mechanism.compressed()
    assert result.accepted
    assert result.mechanism.predict({"x": 3.0}).values["y"] == pytest.approx(3.0)
    assert result.mechanism.laws[0].params == {}


def test_parameter_far_from_neutral_is_not_removed():
    mechanism = _mechanism(
        Binary("mul", Param("a"), Var("x")),
        {"a": Gaussian([2.0], [[0.01]])})
    result = mechanism.compressed()
    assert not result.accepted
    assert result.mechanism is mechanism


def test_prediction_check_rejects_a_parameter_that_looks_neutral():
    # The 95% interval contains 1.0, but removing a=1.05 changes predictions
    # by about 5%; the prediction guard must reject the simplification.
    mechanism = _mechanism(
        Binary("mul", Param("a"), Var("x")),
        {"a": Gaussian([1.05], [[0.05 ** 2]])})
    result = mechanism.compressed(rtol=1e-3)
    assert not result.accepted
    assert result.max_relative_error is not None
    assert result.max_relative_error > 1e-3
    assert result.mechanism is mechanism


def test_parameter_used_in_a_non_neutral_context_is_not_removed():
    mechanism = _mechanism(
        Binary("add", Binary("mul", Param("a"), Var("x")), Param("a")),
        {"a": Gaussian([1.0], [[0.01]])})
    result = mechanism.compressed()
    assert not result.accepted


def test_compression_filters_removed_parameter_units():
    mechanism = _mechanism(
        Binary("mul", Param("a"), Var("x")),
        {"a": Gaussian([1.0], [[0.01]])},
        unit_map={"x": "m", "y": "m", "a": "1"})
    result = mechanism.compressed()
    assert result.accepted
    assert result.mechanism.unit_map == {"x": "m", "y": "m"}
    assert result.mechanism.validate() == []


def test_network_compress_versions_model_and_invalidates_dependents():
    base = _mechanism(
        Binary("mul", Param("a"), Var("x")),
        {"a": Gaussian([1.0], [[0.01]])})
    dependent = Mechanism(
        id="consumer", name="consumer", domain="d",
        entities=[Entity("y"), Entity("z")],
        laws=[Law("use", ["y"], ["z"], {"z": Var("y")})],
        causal_edges=[("y", "z")])
    network = MechanismNetwork()
    network.add(base)
    network.add(dependent)
    result = network.compress("m")
    assert result.accepted
    assert network.get("m").status == "active"
    assert network.get("m").revision == 2
    assert network.get("consumer").status == "invalidated"
    assert len(network.history("m")) == 2
    assert network.get("m").laws[0].params == {}


def test_compression_requires_a_declared_validity_region():
    mechanism = _mechanism(
        Binary("mul", Param("a"), Var("x")),
        {"a": Gaussian([1.0], [[0.01]])})
    mechanism.validity_conditions = []
    result = mechanism.compressed()
    assert not result.accepted
    assert result.design_points == 0


def test_compress_mechanism_is_a_pure_attempt():
    mechanism = _mechanism(
        Binary("mul", Param("a"), Var("x")),
        {"a": Gaussian([1.0], [[0.01]])})
    result = compress_mechanism(mechanism)
    assert result.accepted
    # The original object is untouched; the compressed object is separate.
    assert mechanism.laws[0].params
    assert not result.mechanism.laws[0].params
