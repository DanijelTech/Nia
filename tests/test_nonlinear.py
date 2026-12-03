import numpy as np
import pytest

from nia.causal import (
    CausalGraph,
    NonlinearSCM,
    fit_nonlinear_scm,
)
from nia.expression import Const, Unary, Var


def _true_scm() -> NonlinearSCM:
    graph = CausalGraph(["X", "Y"], {("X", "Y")})
    return NonlinearSCM(
        graph,
        {"X": Const(0.0), "Y": Unary("sin", Var("X"))},
        {"X": 1.0, "Y": 0.1},
    )


def test_sample_and_intervention():
    scm = _true_scm()
    data = scm.sample(2000, np.random.default_rng(0))
    assert data["X"].shape == (2000,)
    assert data["Y"].shape == (2000,)
    interventional = scm.interventional_distribution(
        {"X": 0.7}, n_samples=20000, rng=np.random.default_rng(1))
    mean = interventional.mean()
    assert mean[0] == pytest.approx(0.7, abs=1e-9)
    assert mean[1] == pytest.approx(np.sin(0.7), abs=0.01)


def test_counterfactual_intervention_is_exact():
    scm = _true_scm()
    result = scm.counterfactual_distribution(
        {"X": 0.5}, {"X": 1.0}, n_samples=20000,
        rng=np.random.default_rng(2))
    mean = result.mean()
    assert mean["X"] == pytest.approx(1.0, abs=1e-9)
    assert mean["Y"] == pytest.approx(np.sin(1.0), abs=0.02)
    assert result.effective_sample_size > 100.0
    assert result.distribution.samples().shape[1] == 2


def test_do_removes_incoming_edges_and_keeps_noise_free_target():
    scm = _true_scm()
    mutilated = scm.do({"X": 0.7})
    assert mutilated.graph.parents("X") == set()
    assert mutilated.noise_sd["X"] == 0.0
    assert mutilated.graph.parents("Y") == {"X"}
    assert scm.graph.parents("X") == set()


def test_abduction_modes_and_serialisation():
    scm = _true_scm()
    modes = scm.abduction({"X": 0.5}, n_starts=8,
                          rng=np.random.default_rng(3))
    assert modes
    assert sum(mode.weight for mode in modes) == pytest.approx(1.0)
    assert modes[0].noise["X"] == pytest.approx(0.5, abs=0.01)
    restored = NonlinearSCM.from_dict(scm.to_dict())
    first = scm.sample(100, np.random.default_rng(4))
    second = restored.sample(100, np.random.default_rng(4))
    assert np.allclose(first["X"], second["X"])
    assert np.allclose(first["Y"], second["Y"])


def test_fit_nonlinear_scm_recovers_intervention():
    true = _true_scm()
    data = true.sample(3000, np.random.default_rng(5))
    fitted = fit_nonlinear_scm(data, true.graph, max_params=3)
    truth = true.interventional_mean(
        {"X": 0.7}, n_samples=20000, rng=np.random.default_rng(6))
    estimate = fitted.interventional_mean(
        {"X": 0.7}, n_samples=20000, rng=np.random.default_rng(6))
    assert abs(estimate["Y"] - truth["Y"]) < 0.05
    assert fitted.noise_sd["Y"] == pytest.approx(0.1, abs=0.02)


def test_nonlinear_validation():
    graph = CausalGraph(["X", "Y"], {("X", "Y")})
    with pytest.raises(ValueError):
        NonlinearSCM(graph, {"X": Const(0.0), "Y": Var("X")},
                     {"X": 1.0, "Y": -0.1})
    with pytest.raises(ValueError):
        NonlinearSCM(graph, {"X": Const(0.0)}, {"X": 1.0, "Y": 0.1})
    with pytest.raises(ValueError):
        _true_scm().counterfactual_distribution(
            {"X": 0.5}, {"X": 1.0}, n_samples=50)
