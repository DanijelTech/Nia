import numpy as np
import pytest

from nia.causal import (
    CausalGraph,
    front_door_effect_from_data,
    front_door_sets,
    instrumental_variable_effect,
    instrumental_variables,
    linear_omitted_bias_bounds,
)


def test_front_door_set_detection():
    graph = CausalGraph(
        ["U", "X", "M", "Y"],
        {("U", "X"), ("U", "Y"), ("X", "M"), ("M", "Y")})
    assert front_door_sets(graph, "X", "Y") == [{"M"}]
    # A direct X -> Y edge cannot be intercepted by M alone.
    direct = CausalGraph(
        ["U", "X", "M", "Y"],
        {("U", "X"), ("U", "Y"), ("X", "M"), ("M", "Y"), ("X", "Y")})
    assert front_door_sets(direct, "X", "Y") == []


def test_instrumental_variable_detection():
    graph = CausalGraph(
        ["Z", "U", "X", "Y"],
        {("Z", "X"), ("U", "X"), ("U", "Y"), ("X", "Y")})
    assert instrumental_variables(graph, "X", "Y") == ["Z"]
    confounded_instrument = CausalGraph(
        ["Z", "U", "X", "Y"],
        {("U", "Z"), ("Z", "X"), ("U", "X"), ("U", "Y"), ("X", "Y")})
    assert instrumental_variables(confounded_instrument, "X", "Y") == []


def test_linear_front_door_estimator():
    rng = np.random.default_rng(0)
    n = 5000
    x = rng.normal(size=n)
    mediator = 0.8 * x + rng.normal(0.0, 0.1, n)
    effect = 1.5 * mediator + rng.normal(0.0, 0.1, n)
    estimate, se = front_door_effect_from_data(
        {"X": x, "M": mediator, "Y": effect}, "X", "M", "Y")
    assert estimate == pytest.approx(1.2, abs=0.05)
    assert se > 0.0


def test_instrumental_variable_estimator():
    rng = np.random.default_rng(0)
    n = 5000
    instrument = rng.normal(size=n)
    confounder = rng.normal(size=n)
    x = 0.8 * instrument + 0.6 * confounder + rng.normal(0.0, 0.1, n)
    y = 1.5 * x + 0.7 * confounder + rng.normal(0.0, 0.1, n)
    estimate, se = instrumental_variable_effect(
        {"Z": instrument, "X": x, "Y": y}, "Z", "X", "Y")
    assert estimate == pytest.approx(1.5, abs=0.1)
    assert se > 0.0


def test_sensitivity_bounds_and_errors():
    assert linear_omitted_bias_bounds(1.0, 0.5, 0.4) == (0.8, 1.2)
    with pytest.raises(ValueError):
        linear_omitted_bias_bounds(1.0, -0.1, 0.4)
    with pytest.raises(KeyError):
        front_door_sets(CausalGraph(["X", "Y"], {("X", "Y")}), "X", "missing")
