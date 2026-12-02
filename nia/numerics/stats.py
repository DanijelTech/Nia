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
