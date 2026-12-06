"""Statistical tests and information measures used by discovery layers.

Every test returns a concrete statistic and p-value; none of them decide
causality on their own (see :mod:`nia.causal` for that distinction).
"""
from __future__ import annotations

import numpy as np
from scipy import stats as _st

from .linalg import partial_covariance


def covariance(x: np.ndarray, ddof: int = 1) -> np.ndarray:
    x = np.atleast_2d(np.asarray(x, dtype=float))
    if x.shape[0] == 1:
        return np.zeros((x.shape[1], x.shape[1]))
    return np.cov(x, rowvar=False, ddof=ddof)


def decompose_predictive_variance(
    noise_variance: float | np.ndarray,
    gradient: np.ndarray,
    parameter_covariance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Split a predictive variance into aleatoric and epistemic parts.

    ``aleatoric`` is the irreducible observation noise; ``epistemic`` is the
    variance induced by parameter uncertainty, propagated through the local
    gradient ``g`` as ``g^T C g``.  Both are returned per row so a caller can
    report *why* a prediction is uncertain instead of a single number.
    """
    gradient = np.atleast_2d(np.asarray(gradient, dtype=float))
    covariance = np.asarray(parameter_covariance, dtype=float)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError("parameter_covariance must be a square matrix")
    if gradient.shape[1] != covariance.shape[0]:
        raise ValueError(
            "gradient columns must match the parameter covariance dimension")
    noise = np.asarray(noise_variance, dtype=float)
    if noise.ndim == 0:
        aleatoric = np.full(gradient.shape[0], float(noise))
    else:
        aleatoric = np.broadcast_to(noise.reshape(-1), (gradient.shape[0],)).copy()
    if np.any(aleatoric < 0.0):
        raise ValueError("noise_variance must be non-negative")
    epistemic = np.einsum("ij,jk,ik->i", gradient, covariance, gradient)
    epistemic = np.clip(epistemic, 0.0, None)
    return aleatoric, np.asarray(epistemic, dtype=float)


def ensemble_predictive_variance(
    predictions: np.ndarray,
    variances: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Decompose an ensemble into aleatoric and epistemic variances.

    ``predictions`` and ``variances`` have shape ``(n_models, n_points)``.
    The aleatoric part is the mean within-model variance; the epistemic part
    is the between-model variance of the means.  A single-member ensemble has
    zero epistemic variance rather than a fabricated one.
    """
    predictions = np.asarray(predictions, dtype=float)
    variances = np.asarray(variances, dtype=float)
    if predictions.ndim != 2 or variances.ndim != 2:
        raise ValueError("predictions and variances must be two-dimensional")
    if predictions.shape != variances.shape:
        raise ValueError("predictions and variances must have the same shape")
    if predictions.shape[0] < 1:
        raise ValueError("an ensemble needs at least one member")
    if np.any(variances < 0.0):
        raise ValueError("variances must be non-negative")
    aleatoric = np.mean(variances, axis=0)
    if predictions.shape[0] == 1:
        epistemic = np.zeros(predictions.shape[1])
    else:
        epistemic = np.var(predictions, axis=0, ddof=1)
    return aleatoric, np.asarray(epistemic, dtype=float)


def fisher_z_test(r: float, n: int, k: int = 0) -> float:
    """Two-sided p-value for a (partial) correlation under Fisher's z.

    ``k`` is the number of conditioning variables; the effective sample size
    is ``n - k - 3`` which must be positive.
    """
    n_eff = n - k - 3
    if n_eff <= 0:
        return 1.0
    r = float(np.clip(r, -0.999999, 0.999999))
    z = 0.5 * np.log((1 + r) / (1 - r)) * np.sqrt(n_eff)
    return float(2.0 * _st.norm.sf(abs(z)))


def partial_correlation(
    data: np.ndarray, i: int, j: int, given: list[int]
) -> tuple[float, float]:
    """Partial correlation of columns i,j given columns ``given``.

    Returns ``(r, p_value)``.  Uses the Schur complement of the covariance
    matrix, which is exact for jointly Gaussian data and a consistent
    linear-association measure otherwise.
    """
    data = np.atleast_2d(np.asarray(data, dtype=float))
    n = data.shape[0]
    given = [g for g in given if g not in (i, j)]
    cov = covariance(data)
    sub = partial_covariance(cov, [i, j], given)
    denom = np.sqrt(max(sub[0, 0], 1e-15) * max(sub[1, 1], 1e-15))
    r = float(sub[0, 1] / denom)
    return r, fisher_z_test(r, n, k=len(given))
