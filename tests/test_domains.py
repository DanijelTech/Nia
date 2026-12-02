import numpy as np
import pytest

from nia.domains import IdealGasDomain, OhmDomain, PendulumDomain


def test_ideal_gas_domain():
    rng = np.random.default_rng(0)
    domain = IdealGasDomain()
    data = domain.sample(50, rng)
    assert set(data) == {"T", "V", "P"}
    assert data["P"].size == 50
    gt = domain.ground_truth_mechanism()
    assert gt.predict({"T": 300.0, "V": 0.02}).values["P"] == pytest.approx(8.314 * 300.0 / 0.02)
    assert gt.validate() == []


def test_environments_and_grid():
    rng = np.random.default_rng(0)
    domain = IdealGasDomain()
    envs = domain.environments(30, rng, n_envs=3)
    assert len(envs) == 3
    grid = domain.design_grid(per_dim=3)
    assert len(grid) == 9
    assert set(grid[0]) == {"T", "V"}


def test_ohm_domain():
    domain = OhmDomain()
    gt = domain.ground_truth_mechanism()
    assert gt.predict({"V": 5.0, "R": 10.0}).values["I"] == 0.5


def test_pendulum_domain_trajectory():
    domain = PendulumDomain()
    times, observed, model = domain.sample_trajectory(40, 4.0,
                                                      rng=np.random.default_rng(0))
    assert times.size == 40
    assert observed["theta"].size == 40
    assert model.params["g_over_L"] == 9.81
