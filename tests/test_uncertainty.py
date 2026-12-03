import numpy as np
import pytest

from nia.serialization import dist_from_dict, dist_to_dict
from nia.uncertainty import Empirical, Gaussian, from_samples


def test_gaussian_moments_and_interval():
    g = Gaussian([1.0, 2.0], [[1.0, 0.3], [0.3, 0.5]])
    assert np.allclose(g.mean(), [1.0, 2.0])
    ci = g.credible_interval(0.95)
    assert ci.shape == (2, 2)
    assert ci[0, 0] < 1.0 < ci[0, 1]
    assert g.entropy() > 0


def test_gaussian_conditioning_matches_formula():
    g = Gaussian([0.0, 0.0], [[1.0, 0.5], [0.5, 1.0]])
    cond = g.condition([0], np.array([1.0]))
    assert cond.mean()[0] == 0.5
    assert abs(cond.covariance()[0, 0] - 0.75) < 1e-9


def test_empirical_moments():
    rng = np.random.default_rng(0)
    samples = rng.normal(3.0, 2.0, size=(20000, 1))
    e = Empirical(samples)
    assert abs(e.mean()[0] - 3.0) < 0.1
    assert abs(e.std()[0] - 2.0) < 0.1


def test_from_samples_gaussian():
    rng = np.random.default_rng(0)
    d = from_samples(rng.normal(size=(100, 2)), gaussian=True)
    assert isinstance(d, Gaussian)
    assert d.mean().shape == (2,)


def test_empirical_distribution_roundtrip_is_exact():
    e = Empirical(np.array([[1.0], [2.0], [3.0]]), np.array([0.2, 0.3, 0.5]))
    restored = dist_from_dict(dist_to_dict(e))
    assert np.allclose(restored.samples(), e.samples())
    assert np.allclose(restored.weights(), e.weights())


def test_empirical_accepts_one_dimensional_samples():
    e = Empirical(np.array([1.0, 2.0, 3.0]))
    assert e.samples().shape == (3, 1)
    assert e.mean().shape == (1,)
    assert e.credible_interval(0.9).shape == (1, 2)


def test_empirical_rejects_invalid_weights():
    with pytest.raises(ValueError):
        Empirical(np.array([[1.0], [2.0]]), np.array([1.0]))
    with pytest.raises(ValueError):
        Empirical(np.array([[1.0], [2.0]]), np.array([1.0, -1.0]))
    with pytest.raises(ValueError):
        Empirical(np.array([[1.0], [2.0]]), np.array([0.0, 0.0]))


def test_gaussian_condition_validates_indices():
    g = Gaussian([0.0, 0.0], np.eye(2))
    with pytest.raises(ValueError):
        g.condition([0, 0], np.array([1.0, 2.0]))
    with pytest.raises(IndexError):
        g.condition([2], np.array([1.0]))
    with pytest.raises(ValueError):
        g.condition([0, 1], np.array([1.0]))


def test_from_samples_rejects_single_gaussian_sample():
    with pytest.raises(ValueError):
        from_samples(np.array([[1.0, 2.0]]), gaussian=True)
