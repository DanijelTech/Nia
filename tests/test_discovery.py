import numpy as np
import pytest

from nia.discovery import (
    invariant_causal_prediction,
    refit_symbolic_model,
    symbolic_regression,
)
from nia.discovery.symbolic import classify_form


def test_icp_recovers_causal_parent_under_confounding():
    rng = np.random.default_rng(0)
    envs = []
    for k in range(5):
        n = 800
        x1 = rng.normal(k * 1.5, 1.0, size=n)
        a = 0.2 + k * 0.8
        x2 = a * x1 + rng.normal(0, 0.5, size=n)
        y = 2.0 * x1 + rng.normal(0, 0.3, size=n)
        envs.append({"X1": x1, "X2": x2, "Y": y})
    result = invariant_causal_prediction(envs, "Y", ["X1", "X2"], alpha=0.001)
    assert result.estimated_parents == {"X1"}


def test_symbolic_regression_recovers_power_law():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.5, 2.0, 400)
    y = 3.0 * x ** 2 + rng.normal(0, 0.01, 400)
    model = symbolic_regression({"x": x}, y, max_nodes=4)
    assert model.r2 > 0.999
    assert model.param_value == pytest.approx(3.0, rel=0.02)


def test_symbolic_regression_recovers_ratio_law():
    rng = np.random.default_rng(0)
    t = rng.uniform(200, 400, 500)
    v = rng.uniform(0.01, 0.05, 500)
    p = 8.314 * t / v
    model = symbolic_regression({"T": t, "V": v}, p, max_nodes=4)
    assert classify_form(model.expr) == "ratio_law"
    assert model.param_value == pytest.approx(8.314, rel=0.01)


def test_refit_holds_structure_fixed():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.5, 2.0, 200)
    y = 2.0 * x
    model = symbolic_regression({"x": x}, y, max_nodes=3)
    x2 = rng.uniform(0.5, 2.0, 100)
    y2 = 5.0 * x2
    refit = refit_symbolic_model(model, {"x": x2}, y2)
    assert refit.param_value == pytest.approx(5.0, rel=0.01)
    assert str(refit.expr) == str(model.expr)


def test_classify_forms():
    from nia.expression import Binary, Param, Unary, Var
    assert classify_form(Binary("mul", Param("a"), Binary("div", Var("x"), Var("y")))) == "ratio_law"
    assert classify_form(Binary("mul", Param("a"), Binary("mul", Var("x"), Var("y")))) == "product_law"
    assert classify_form(Binary("mul", Param("a"), Unary("sqrt", Var("x")))) == "sqrt_law"
