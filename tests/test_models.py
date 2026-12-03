import numpy as np
import pytest

from nia.expression import Binary, Param, Unary, Var
from nia.models import BayesianLinearRegression, ODEModel
from nia.uncertainty import Gaussian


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


def test_ode_fit_preserves_joint_parameter_covariance():
    rng = np.random.default_rng(0)
    derivs = _pendulum_derivatives()
    truth = ODEModel(["theta", "omega"], derivs, ["g_over_L", "damping"],
                     {"g_over_L": 9.81, "damping": 0.2})
    times = np.linspace(0, 5, 80)
    clean = truth.simulate({"theta": 0.8, "omega": 0.0}, times)
    observed = {k: v + rng.normal(0, 0.005, size=v.size) for k, v in clean.items()}
    fit = ODEModel.fit(["theta", "omega"], derivs, ["g_over_L", "damping"],
                       times, observed, {"theta": 0.8, "omega": 0.0},
                       {"g_over_L": 8.0, "damping": 0.5})
    assert fit.param_covariance is not None
    assert fit.param_covariance.shape == (2, 2)
    assert np.allclose(fit.param_covariance, fit.param_covariance.T)
    restored = ODEModel.from_dict(fit.to_dict())
    assert np.allclose(restored.param_covariance, fit.param_covariance)


def test_trajectory_uncertainty_uses_parameter_distributions():
    derivs = _pendulum_derivatives()
    model = ODEModel(["theta", "omega"], derivs, ["g_over_L", "damping"],
                     {"g_over_L": 9.81, "damping": 0.2},
                     {"g_over_L": Gaussian([9.81], [[0.01]]),
                      "damping": Gaussian([0.2], [[0.001]])})
    times = np.linspace(0, 1, 10)
    result = model.trajectory_uncertainty(
        {"theta": 0.5, "omega": 0.0}, times, n_samples=20,
        rng=np.random.default_rng(0))
    assert set(result) == {"theta", "omega"}
    for mean, std in result.values():
        assert mean.shape == times.shape
        assert std.shape == times.shape
        assert np.all(std >= 0.0)


def test_bayesian_rejects_wrong_design_shape():
    model = BayesianLinearRegression(2, noise_var=0.1)
    with pytest.raises(ValueError):
        model.fit(np.ones((5, 3)), np.zeros(5))
    with pytest.raises(ValueError):
        model.update(np.ones(3), 0.0)
    with pytest.raises(ValueError):
        model.predict(np.ones((1, 3)))
    with pytest.raises(ValueError):
        BayesianLinearRegression(2, prior_mean=np.zeros(3))


def test_ode_rejects_zero_substeps():
    derivs = _pendulum_derivatives()
    model = ODEModel(["theta", "omega"], derivs, ["g_over_L", "damping"],
                     {"g_over_L": 9.81, "damping": 0.2})
    times = np.linspace(0, 1, 5)
    with pytest.raises(ValueError):
        model.simulate({"theta": 0.5, "omega": 0.0}, times, substeps=0)
    observed = model.simulate({"theta": 0.5, "omega": 0.0}, times)
    with pytest.raises(ValueError):
        ODEModel.fit(["theta", "omega"], derivs, ["g_over_L", "damping"],
                     times, observed, {"theta": 0.5, "omega": 0.0},
                     {"g_over_L": 9.0, "damping": 0.3}, substeps=0)


def test_ode_serialisation_roundtrip():
    derivs = _pendulum_derivatives()
    model = ODEModel(["theta", "omega"], derivs, ["g_over_L", "damping"],
                     {"g_over_L": 9.81, "damping": 0.2})
    restored = ODEModel.from_dict(model.to_dict())
    times = np.linspace(0, 1, 10)
    assert np.allclose(restored.simulate({"theta": 0.5, "omega": 0.0}, times)["theta"],
                       model.simulate({"theta": 0.5, "omega": 0.0}, times)["theta"])
