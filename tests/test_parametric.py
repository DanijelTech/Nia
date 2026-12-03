import numpy as np
import pytest

from nia.discovery.selection import ModelClassCandidate, select_model_class
from nia.discovery.parametric import (
    constant_bic,
    false_discovery_guard,
    fit_parametric_model,
    parametric_regression,
    permutation_pvalue,
    select_parametric,
    templates,
)


def test_power_law_recovers_kepler_exponent():
    rng = np.random.default_rng(0)
    semi_major = rng.uniform(1.0e10, 5.0e11, 200)
    mu = 1.32712440018e20
    period_squared = semi_major ** 3 / mu
    model = select_parametric({"a": semi_major}, period_squared)
    assert model.r2 > 0.999
    assert model.params["p1"] == pytest.approx(3.0, rel=0.01)
    assert model.params["p0"] == pytest.approx(1.0 / mu, rel=0.02)


def test_product_power_recovers_two_exponents():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.5, 2.0, 300)
    z = rng.uniform(0.5, 2.0, 300)
    target = 2.0 * x ** 1.5 * z ** 0.5
    model = select_parametric({"x": x, "z": z}, target, max_params=3)
    assert model.r2 > 0.999
    assert model.params["p0"] == pytest.approx(2.0, rel=0.02)
    assert model.params["p1"] == pytest.approx(1.5, rel=0.02)
    assert model.params["p2"] == pytest.approx(0.5, rel=0.02)


def test_exponential_decay_and_uncertainty():
    rng = np.random.default_rng(0)
    times = np.linspace(0.0, 5.0, 200)
    target = 3.0 * np.exp(-0.7 * times) + rng.normal(0.0, 1e-5, times.size)
    model = select_parametric({"t": times}, target)
    assert model.r2 > 0.999
    assert model.params["p0"] == pytest.approx(3.0, rel=0.02)
    assert abs(model.params["p1"]) == pytest.approx(0.7, rel=0.02)
    assert model.predictive_std({"t": times}).shape == times.shape
    distributions = model.parameter_distributions()
    assert set(distributions) == set(model.param_names)
    law = model.to_law("decay", ["t"], "y")
    assert law.outputs == ["y"]


def test_parameter_uncertainty_covers_truth():
    rng = np.random.default_rng(0)
    times = np.linspace(0.0, 5.0, 300)
    target = 3.0 * np.exp(-0.7 * times) + rng.normal(0.0, 0.01, times.size)
    model = select_parametric({"t": times}, target)
    truth = {"p0": 3.0, "p1": -0.7}
    distributions = model.parameter_distributions()
    for name, expected in truth.items():
        distribution = distributions[name]
        assert abs(float(distribution.mean()[0]) - expected) <= 3.0 * float(
            distribution.std()[0])


def test_ratio_law_and_bic_ordering():
    rng = np.random.default_rng(0)
    temperature = rng.uniform(200.0, 400.0, 200)
    volume = rng.uniform(0.01, 0.05, 200)
    pressure = 8.314 * temperature / volume
    ranked = parametric_regression({"T": temperature, "V": volume}, pressure)
    assert ranked
    assert ranked[0].bic <= ranked[-1].bic
    assert ranked[0].params["p0"] == pytest.approx(8.314, rel=0.01)


def test_false_discovery_guard_and_permutation():
    rng = np.random.default_rng(0)
    times = np.linspace(0.0, 5.0, 200)
    signal = 3.0 * np.exp(-0.7 * times) + rng.normal(0.0, 1e-5, times.size)
    model = select_parametric({"t": times}, signal)
    p_value = permutation_pvalue(model, {"t": times}, signal, n_perm=60, rng=rng)
    assert p_value <= 0.05
    assert false_discovery_guard(model, {"t": times}, signal,
                                 n_perm=60, rng=rng)
    noise = rng.normal(size=200)
    noise_model = select_parametric({"t": times}, noise)
    assert not false_discovery_guard(noise_model, {"t": times}, noise,
                                     min_r2=0.5, n_perm=60, rng=rng)


def test_model_class_selection_by_bic():
    candidates = [
        ModelClassCandidate("algebraic", "algebraic", 120.0),
        ModelClassCandidate("ode", "ode", 80.0),
        ModelClassCandidate("scm", "scm", 140.0),
    ]
    assert select_model_class(candidates).name == "ode"
    with pytest.raises(ValueError):
        select_model_class([])
    with pytest.raises(ValueError):
        ModelClassCandidate("bad", "neural", 1.0)


def test_template_library_and_constant_bic():
    library = templates(["x", "y"], max_params=3)
    assert len(library) >= 10
    assert len({str(item.expr) for item in library}) == len(library)
    target = np.full(50, 3.0)
    assert np.isfinite(constant_bic(target))
    with pytest.raises(ValueError):
        fit_parametric_model(library[0], {"x": np.arange(5.0)}, np.arange(4.0))
