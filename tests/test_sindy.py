import numpy as np
import pytest

from nia.discovery.sindy import (
    polynomial_library,
    sindy,
    sindy_from_segments,
)
from nia.domains import PendulumDomain
from nia.models import ODEModel


def test_polynomial_library_terms():
    library = polynomial_library(["x", "y"], degree=2, include_sin=True)
    names = [name for name, _ in library]
    assert "1" in names
    assert "x" in names
    assert "x*x" in names
    assert "x*y" in names
    assert "sin(x)" in names
    with pytest.raises(ValueError):
        polynomial_library(["x"], degree=0)


def test_sindy_recovers_exponential_decay():
    times = np.linspace(0.0, 5.0, 200)
    values = 2.0 * np.exp(-0.5 * times)
    model = sindy(times, {"x": values}, ["x"], degree=1, threshold=0.05)
    assert model.coefficient("x", "x") == pytest.approx(-0.5, abs=0.01)
    assert model.coefficient("x", "1") == pytest.approx(0.0, abs=0.01)
    assert model.r2["x"] > 0.999
    odemodel = model.to_odemodel()
    simulated = odemodel.simulate({"x": 2.0}, times)["x"]
    assert np.max(np.abs(simulated - values)) < 1e-3
    restored = ODEModel.from_dict(odemodel.to_dict())
    assert np.allclose(restored.simulate({"x": 2.0}, times)["x"],
                       simulated)


def test_sindy_recovers_pendulum_structure():
    domain = PendulumDomain()
    segments = []
    for index, theta0 in enumerate((0.4, 0.8, 1.2, 1.6)):
        times, observed, _ = domain.sample_trajectory(
            120, 5.0, theta0=theta0, noise_sd=0.002,
            rng=np.random.default_rng(index))
        segments.append((times, observed))
    model = sindy_from_segments(
        segments, ["theta", "omega"], degree=2, include_sin=True,
        threshold=0.1, derivative_method="local_polynomial")
    assert model.coefficient("theta", "omega") == pytest.approx(1.0, abs=0.05)
    assert model.coefficient("omega", "sin(theta)") == pytest.approx(-9.81, abs=0.5)
    assert model.coefficient("omega", "omega") == pytest.approx(-0.2, abs=0.05)
    assert min(model.r2.values()) > 0.99
    odemodel = model.to_odemodel()
    simulated = odemodel.simulate({"theta": 0.8, "omega": 0.0}, np.linspace(0, 2, 50))
    assert simulated["theta"].shape == (50,)


def test_sindy_validates_inputs():
    with pytest.raises(ValueError):
        sindy(np.array([0.0, 1.0]), {"x": np.array([1.0, 2.0])}, ["x"])
    with pytest.raises(ValueError):
        sindy_from_segments([], ["x"])
    with pytest.raises(ValueError):
        sindy(np.linspace(0, 1, 10), {"x": np.arange(9.0)}, ["x"])
