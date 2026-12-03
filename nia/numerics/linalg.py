"""Linear-algebra helpers with explicit numerical hygiene.

All covariance-style operations symmetrise their input and add a tiny jitter
when a Cholesky/solve would otherwise fail.  Failures are never silently
swallowed: if the jitter budget is exhausted the caller gets an exception.
"""
from __future__ import annotations

import numpy as np

_JITTER = 1e-10
_JITTER_STEPS = 8


def nearest_psd(a: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Project a symmetric matrix onto the PSD cone (eigenvalue clipping)."""
    a = 0.5 * (a + a.T)
    w, v = np.linalg.eigh(a)
    w = np.clip(w, eps, None)
    return np.asarray((v * w) @ v.T, dtype=float)


def safe_solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve a x = b, escalating jitter only if the factorization fails."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.linalg.norm(a) < 1e-12:
        raise np.linalg.LinAlgError("matrix is numerically zero")
    for step in range(_JITTER_STEPS):
        try:
            return np.linalg.solve(a + step * _JITTER * np.eye(a.shape[0]), b)
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("matrix remains singular after jitter escalation")


def safe_inv(a: np.ndarray) -> np.ndarray:
    """Invert a matrix through safe_solve against the identity."""
    a = np.asarray(a, dtype=float)
    return safe_solve(a, np.eye(a.shape[0]))


def logdet(a: np.ndarray) -> float:
    """Log-determinant via Cholesky; raises for non-positive-definite input."""
    a = 0.5 * (np.asarray(a, dtype=float) + np.asarray(a, dtype=float).T)
    for step in range(_JITTER_STEPS):
        try:
            c = np.linalg.cholesky(a + step * _JITTER * np.eye(a.shape[0]))
            return 2.0 * float(np.sum(np.log(np.diag(c))))
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("matrix is not positive definite after jitter")


def gaussian_entropy(cov: np.ndarray) -> float:
    """Differential entropy of N(0, cov) in nats."""
    d = cov.shape[0]
    return float(0.5 * (d * np.log(2.0 * np.pi * np.e) + logdet(cov)))


def partial_covariance(cov: np.ndarray, idx: list[int], given: list[int]) -> np.ndarray:
    """Covariance of variables ``idx`` conditioned on ``given`` (Schur complement)."""
    cov = np.asarray(cov, dtype=float)
    idx = list(idx)
    given = list(given)
    if not given:
        return np.asarray(cov[np.ix_(idx, idx)], dtype=float)
    c_xx = cov[np.ix_(idx, idx)]
    c_xz = cov[np.ix_(idx, given)]
    c_zz = cov[np.ix_(given, given)]
    return np.asarray(c_xx - c_xz @ safe_solve(c_zz, c_xz.T), dtype=float)


def mahalanobis(x: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Squared Mahalanobis distance of each row of x from ``mean``."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    diff = x - np.asarray(mean, dtype=float)
    inv = safe_inv(nearest_psd(cov))
    return np.asarray(np.einsum("ij,jk,ik->i", diff, inv, diff), dtype=float)
