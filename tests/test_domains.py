import json

import numpy as np
import pytest

from nia.__main__ import main
from nia.consistency import check_mechanism_units
from nia.domains import (
    DarcyDomain, IdealGasDomain, MassActionDomain, OhmDomain, PendulumDomain,
)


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


def test_domain_rejects_incomplete_bounds():
    domain = IdealGasDomain()
    with pytest.raises(ValueError):
        domain.sample(5, np.random.default_rng(0), bounds={"T": (200.0, 300.0)})
    with pytest.raises(ValueError):
        domain.design_grid(per_dim=0)


def test_ohm_domain():
    domain = OhmDomain()
    gt = domain.ground_truth_mechanism()
    assert gt.predict({"V": 5.0, "R": 10.0}).values["I"] == 0.5


def test_mass_action_domain():
    domain = MassActionDomain()
    ground_truth = domain.ground_truth_mechanism()
    prediction = ground_truth.predict({"A": 2.0, "B": 3.0}).values["rate"]
    assert prediction == pytest.approx(9.0)
    assert ground_truth.validate() == []
    report = check_mechanism_units([ground_truth])
    assert report.is_consistent
    assert report.checked_laws == 1
    data = domain.sample(40, np.random.default_rng(0))
    assert set(data) == {"A", "B", "rate"}
    assert data["rate"].size == 40


def test_darcy_domain():
    domain = DarcyDomain()
    ground_truth = domain.ground_truth_mechanism()
    prediction = ground_truth.predict(
        {"area": 5.0, "gradient": 0.01}).values["flow"]
    assert prediction == pytest.approx(5.0e-5)
    assert ground_truth.validate() == []
    report = check_mechanism_units([ground_truth])
    assert report.is_consistent
    data = domain.sample(40, np.random.default_rng(0))
    assert set(data) == {"area", "gradient", "flow"}
    assert data["flow"].size == 40


def test_pendulum_domain_trajectory():
    domain = PendulumDomain()
    times, observed, model = domain.sample_trajectory(40, 4.0,
                                                      rng=np.random.default_rng(0))
    assert times.size == 40
    assert observed["theta"].size == 40
    assert model.params["g_over_L"] == 9.81


def test_pendulum_domain_fits_from_trajectory():
    domain = PendulumDomain()
    times, observed, _ = domain.sample_trajectory(
        90, 4.0, noise_sd=0.002, rng=np.random.default_rng(0))
    fit = domain.fit_from_trajectory(times, observed)
    assert fit.params["g_over_L"] == pytest.approx(9.81, rel=0.02)
    assert fit.params["damping"] == pytest.approx(0.2, abs=0.03)
    assert fit.param_covariance is not None


def test_cli_pendulum_report(capsys):
    assert main(["--domain", "pendulum", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["domain"] == "pendulum"
    assert set(report["fitted_params"]) == {"g_over_L", "damping"}
    assert report["param_std"]["g_over_L"] > 0.0
