import numpy as np
import pytest

from nia.core.invariants import (
    discover_polynomial_invariants,
    invariant_residuals,
)
from nia.discovery.parametric import fit_mass_action, select_parametric
from nia.discovery.sindy import local_polynomial_derivative
from nia.discovery.symbolic import classify_form
from nia.expression import Binary, Const, Param, Var


def test_mass_action_recovers_integer_orders():
    rng = np.random.default_rng(0)
    concentration_a = rng.uniform(0.5, 2.0, 500)
    concentration_b = rng.uniform(0.5, 2.0, 500)
    rate = 2.0 * concentration_a ** 2 * concentration_b + rng.normal(
        0.0, 0.01, 500)
    model = fit_mass_action(
        {"A": concentration_a, "B": concentration_b}, rate, max_order=3)
    assert model.params["p0"] == pytest.approx(2.0, abs=0.01)
    assert classify_form(model.expr) == "mass_action"
    predicted = model.predict({"A": np.array([1.0]),
                               "B": np.array([1.0])})
    assert predicted[0] == pytest.approx(2.0, abs=0.01)


def test_mass_action_is_part_of_the_selected_grammar():
    rng = np.random.default_rng(1)
    x = rng.uniform(0.5, 2.0, 400)
    y = rng.uniform(0.5, 2.0, 400)
    target = 1.5 * x ** 2 * y + rng.normal(0.0, 0.01, 400)
    model = select_parametric({"x": x, "y": y}, target, max_params=3)
    assert "pow" in str(model.expr)
    assert classify_form(model.expr) == "mass_action"


def test_classify_form_distinguishes_mass_action_from_product():
    mass = Binary(
        "mul", Param("k"),
        Binary("mul", Binary("pow", Var("A"), Const(2.0)), Var("B")))
    product = Binary("mul", Param("k"), Binary("mul", Var("A"), Var("B")))
    assert classify_form(mass) == "mass_action"
    assert classify_form(product) == "product_law"


def test_polynomial_invariant_finds_harmonic_energy():
    times = np.linspace(0.0, 2.0 * np.pi, 240)
    data = {"x": np.cos(times), "v": np.sin(times)}
    invariants = discover_polynomial_invariants(data, degree=2)
    energy = [
        invariant for invariant in invariants
        if invariant.variables == {"x", "v"}
        and "pow" in str(invariant.expression)
    ]
    assert energy
    invariant = energy[0]
    assert invariant.target == pytest.approx(1.0, abs=1e-6)
    residuals = invariant_residuals(invariant, data)
    assert float(np.max(np.abs(residuals))) < 1e-6


def test_polynomial_invariant_rejects_trivial_single_variable_constants():
    rng = np.random.default_rng(2)
    data = {"x": np.ones(100), "v": rng.normal(size=100)}
    invariants = discover_polynomial_invariants(data, degree=2)
    assert all(invariant.variables != {"x"} for invariant in invariants)
    assert all(len(invariant.variables) >= 2 for invariant in invariants)


def test_local_polynomial_derivative_beats_noisy_gradient():
    rng = np.random.default_rng(3)
    times = np.linspace(0.0, 5.0, 240)
    clean = np.sin(times)
    noisy = clean + rng.normal(0.0, 0.01, times.size)
    gradient = np.gradient(noisy, times)
    robust = local_polynomial_derivative(
        times, noisy, window_length=9, polyorder=2)
    truth = np.cos(times)
    gradient_error = float(np.sqrt(np.mean((gradient - truth) ** 2)))
    robust_error = float(np.sqrt(np.mean((robust - truth) ** 2)))
    assert robust_error < gradient_error


def test_local_polynomial_derivative_handles_nonuniform_time():
    rng = np.random.default_rng(4)
    times = np.sort(rng.uniform(0.0, 5.0, 200))
    values = times ** 2
    derivative = local_polynomial_derivative(
        times, values, window_length=7, polyorder=2)
    assert np.max(np.abs(derivative - 2.0 * times)) < 1e-8


def test_local_polynomial_derivative_validates_inputs():
    times = np.linspace(0.0, 1.0, 20)
    with pytest.raises(ValueError):
        local_polynomial_derivative(times, times, window_length=4)
    with pytest.raises(ValueError):
        local_polynomial_derivative(times, times, window_length=3,
                                    polyorder=2)
    with pytest.raises(ValueError):
        local_polynomial_derivative(times[:2], times[:2], window_length=5)
    with pytest.raises(ValueError):
        local_polynomial_derivative(
            np.array([0.0, 1.0, 0.5, 2.0, 3.0]),
            np.arange(5.0), window_length=3)
