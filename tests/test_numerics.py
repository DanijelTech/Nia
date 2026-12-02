import numpy as np
import pytest

from nia.numerics import (
    fisher_z_test,
    gaussian_entropy,
    mahalanobis,
    nearest_psd,
    partial_correlation,
    safe_inv,
    safe_solve,
)


def test_safe_solve_and_inv():
    a = np.array([[2.0, 0.5], [0.5, 1.0]])
    b = np.array([1.0, 2.0])
    x = safe_solve(a, b)
    assert np.allclose(a @ x, b)
    assert np.allclose(a @ safe_inv(a), np.eye(2))


def test_singular_matrix_raises():
    with pytest.raises(np.linalg.LinAlgError):
        safe_solve(np.zeros((2, 2)), np.ones(2))


def test_nearest_psd_clips_negative_eigenvalues():
    a = np.array([[1.0, 2.0], [2.0, 1.0]])
    psd = nearest_psd(a)
    assert np.all(np.linalg.eigvalsh(psd) > 0)


def test_partial_correlation_removes_common_cause():
    rng = np.random.default_rng(0)
    z = rng.normal(size=4000)
    x = z + rng.normal(0, 0.5, 4000)
    y = z + rng.normal(0, 0.5, 4000)
    data = np.column_stack([x, y, z])
    r_cond, p_cond = partial_correlation(data, 0, 1, [2])
    r_marg, p_marg = partial_correlation(data, 0, 1, [])
    assert abs(r_marg) > 0.5
    assert abs(r_cond) < 0.1
    assert p_cond > 0.01
    assert p_marg < 0.01


def test_fisher_z_small_sample_is_uninformative():
    assert fisher_z_test(0.5, n=3) == 1.0


def test_mahalanobis_grows_with_distance():
    mean = np.zeros(2)
    cov = np.eye(2)
    d = mahalanobis(np.array([[0.0, 0.0], [3.0, 0.0]]), mean, cov)
    assert d[0] == 0.0
    assert d[1] == pytest.approx(9.0)


def test_gaussian_entropy_positive():
    assert gaussian_entropy(np.eye(3)) > 0
