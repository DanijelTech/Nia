import numpy as np
import pytest

from nia.expression import Binary, Param, Unary, Var
from nia.models import BayesianLinearRegression, ODEModel


def test_bayesian_regression_recovers_coefficients():
    rng = np.random.default_rng(0)
    x = np.column_stack([np.ones(300), rng.normal(size=300)])
    y = x @ np.array([2.0, -3.0]) + rng.normal(0, 0.5, 300)
    model = BayesianLinearRegression(2, noise_var=0.25).fit(x, y)
    assert np.allclose(model.posterior_mean, [2.0, -3.0], atol=0.15)
    aleatoric, epistemic = model.predictive_components(x[:5])
    assert np.allclose(aleatoric, 0.25)
    assert np.all(epistemic > 0)
    assert np.isfinite(model.log_evidence(x, y))


def test_sequential_update_matches_batch():
    rng = np.random.default_rng(0)
    x = np.column_stack([np.ones(100), rng.normal(size=100)])
    y = x @ np.array([1.0, 2.0]) + rng.normal(0, 0.3, 100)
    batch = BayesianLinearRegression(2, noise_var=0.09).fit(x, y)
    online = BayesianLinearRegression(2, noise_var=0.09)
    for xi, yi in zip(x, y):
        online.update(xi, yi)
    assert np.allclose(online.posterior_mean, batch.posterior_mean)


def _pendulum_derivatives():
    theta, omega = Var("theta"), Var("omega")
    return {
        "theta": omega,
        "omega": Binary("sub",
                        Unary("neg", Binary("mul", Param("g_over_L"), Unary("sin", theta))),
                        Binary("mul", Param("damping"), omega)),
    }


def test_ode_fit_recovers_pendulum_parameters():
    rng = np.random.default_rng(0)
    derivs = _pendulum_derivatives()
    truth = ODEModel(["theta", "omega"], derivs, ["g_over_L", "damping"],
                     {"g_over_L": 9.81, "damping": 0.2})
    times = np.linspace(0, 5, 100)
    clean = truth.simulate({"theta": 0.8, "omega": 0.0}, times)
    observed = {k: v + rng.normal(0, 0.005, size=v.size) for k, v in clean.items()}
    fit = ODEModel.fit(["theta", "omega"], derivs, ["g_over_L", "damping"],
                       times, observed, {"theta": 0.8, "omega": 0.0},
                       {"g_over_L": 8.0, "damping": 0.5})
    assert fit.params["g_over_L"] == pytest.approx(9.81, rel=0.02)
    assert fit.params["damping"] == pytest.approx(0.2, abs=0.03)
    assert "g_over_L" in fit.param_distributions


def test_ode_serialisation_roundtrip():
    derivs = _pendulum_derivatives()
    model = ODEModel(["theta", "omega"], derivs, ["g_over_L", "damping"],
                     {"g_over_L": 9.81, "damping": 0.2})
    restored = ODEModel.from_dict(model.to_dict())
    times = np.linspace(0, 1, 10)
    assert np.allclose(restored.simulate({"theta": 0.5, "omega": 0.0}, times)["theta"],
                       model.simulate({"theta": 0.5, "omega": 0.0}, times)["theta"])
