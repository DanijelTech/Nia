import numpy as np
import pytest

from nia.exploration import (
    DiscreteHypothesis,
    GaussianHypothesis,
    HypothesisSet,
    expected_information_gain_discrete,
    linear_design_information_gain,
    select_experiment,
)
from nia.models import BayesianLinearRegression


def _flat(x):
    return np.zeros(x.shape[0]), np.ones(x.shape[0])


def _sloped(x):
    return 2.0 * x[:, 0], np.ones(x.shape[0])


def test_hypothesis_posterior_concentrates():
    hs = HypothesisSet([GaussianHypothesis("flat", _flat),
                        GaussianHypothesis("sloped", _sloped)])
    x = np.array([[1.0], [2.0]])
    y = np.array([2.0, 4.0])
    posterior = hs.posterior(x, y)
    assert posterior[1] > 0.99
    assert hs.best(x, y)[0] == "sloped"
    assert hs.bayes_factor(1, 0, x, y) > 1.0


def test_bayes_factor_includes_priors():
    flat = GaussianHypothesis("flat", _flat, prior=1.0)
    sloped = GaussianHypothesis("sloped", _flat, prior=3.0)
    hs = HypothesisSet([flat, sloped])
    x = np.array([[0.0]])
    y = np.array([0.0])
    assert hs.bayes_factor(1, 0, x, y) == pytest.approx(3.0)


def test_discrete_information_gain_is_exact():
    a = DiscreteHypothesis("A", [0, 1], lambda x: np.tile([0.9, 0.1], (x.shape[0], 1)))
    b = DiscreteHypothesis("B", [0, 1], lambda x: np.tile([0.1, 0.9], (x.shape[0], 1)))
    eig = expected_information_gain_discrete([a, b], np.array([0.5, 0.5]), np.array([0.0]))
    expected = np.log(2) + 0.9 * np.log(0.9) + 0.1 * np.log(0.1)
    assert eig == pytest.approx(expected, abs=1e-6)


def test_select_experiment_prefers_discriminative_point():
    hypotheses = [GaussianHypothesis("flat", _flat),
                  GaussianHypothesis("sloped", _sloped)]
    candidates = [np.array([[0.0]]), np.array([[0.5]]), np.array([[3.0]])]
    best, scores = select_experiment(candidates, hypotheses, np.array([0.5, 0.5]),
                                     n_samples=8000, rng=np.random.default_rng(0))
    assert best[0, 0] == 3.0
    assert scores[0][1] >= scores[-1][1]


def test_linear_design_gain_increases_with_leverage():
    model = BayesianLinearRegression(2, noise_var=0.1)
    gains = linear_design_information_gain(model, np.array([[0.0], [1.0], [5.0]]))
    assert gains[0] < gains[1] < gains[2]
