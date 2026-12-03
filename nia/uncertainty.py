"""Probability distributions used to express NIA's uncertainty.

NIA must never present a point estimate as if it were knowledge.  Every
learned quantity is therefore carried as a :class:`Distribution` that can
report its mean, dispersion, credible interval and entropy.  Two concrete
implementations are provided: Gaussian (analytic, used by the linear and
causal layers) and Empirical (bootstrap/sample based, used when no
parametric form is justified).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .numerics import gaussian_entropy, nearest_psd


class Distribution(ABC):
    """Abstract continuous or discrete distribution over a real vector."""

    @abstractmethod
    def sample(self, n: int, rng: np.random.Generator | None = None) -> NDArray[np.float64]:
        """Draw ``n`` samples; shape (n, dim) for vectors."""

    @abstractmethod
    def mean(self) -> NDArray[np.float64]:
        """Posterior mean."""

    @abstractmethod
    def covariance(self) -> NDArray[np.float64]:
        """Covariance matrix (aleatoric + epistemic as represented)."""

    @abstractmethod
    def entropy(self) -> float:
        """Differential (or Shannon) entropy in nats."""

    def credible_interval(self, level: float = 0.95) -> NDArray[np.float64]:
        """Per-dimension equal-tailed credible interval, shape (dim, 2)."""
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie in (0, 1)")
        tail = (1.0 - level) / 2.0
        samples = self.sample(20000, np.random.default_rng(0))
        lo = np.quantile(samples, tail, axis=0)
        hi = np.quantile(samples, 1.0 - tail, axis=0)
        return np.column_stack([lo, hi])

    def std(self) -> NDArray[np.float64]:
        return np.sqrt(np.clip(np.diag(self.covariance()), 0.0, None))


class Gaussian(Distribution):
    """Multivariate normal N(mean, cov)."""

    def __init__(self, mean: ArrayLike, cov: ArrayLike) -> None:
        self._mean: NDArray[np.float64] = np.atleast_1d(np.asarray(mean, dtype=float))
        cov_array = np.atleast_2d(np.asarray(cov, dtype=float))
        if cov_array.shape != (self._mean.size, self._mean.size):
            raise ValueError("covariance shape does not match mean")
        self._cov: NDArray[np.float64] = nearest_psd(cov_array)

    def sample(self, n: int, rng: np.random.Generator | None = None) -> NDArray[np.float64]:
        rng = rng or np.random.default_rng()
        return np.asarray(rng.multivariate_normal(self._mean, self._cov, size=n), dtype=float)

    def mean(self) -> NDArray[np.float64]:
        return self._mean.copy()

    def covariance(self) -> NDArray[np.float64]:
        return self._cov.copy()

    def entropy(self) -> float:
        return gaussian_entropy(self._cov)

    def credible_interval(self, level: float = 0.95) -> NDArray[np.float64]:
        from scipy.stats import norm

        z = norm.ppf(0.5 + level / 2.0)
        sd = self.std()
        return np.column_stack([self._mean - z * sd, self._mean + z * sd])

    def condition(self, idx: list[int], values: ArrayLike) -> "Gaussian":
        """Exact Gaussian conditioning p(remaining | idx = values)."""
        idx = list(idx)
        if len(set(idx)) != len(idx):
            raise ValueError("conditioning indices must be unique")
        if any(i < 0 or i >= self._mean.size for i in idx):
            raise IndexError("conditioning index out of range")
        vals = np.atleast_1d(np.asarray(values, dtype=float))
        if vals.size != len(idx):
            raise ValueError("values must match the number of conditioning indices")
        keep = [i for i in range(self._mean.size) if i not in idx]
        if not keep:
            return Gaussian(np.array([]), np.zeros((0, 0)))
        from .numerics import safe_solve

        m1, m2 = self._mean[idx], self._mean[keep]
        c11 = self._cov[np.ix_(idx, idx)]
        c21 = self._cov[np.ix_(keep, idx)]
        c22 = self._cov[np.ix_(keep, keep)]
        new_mean = m2 + c21 @ safe_solve(c11, vals - m1)
        new_cov = c22 - c21 @ safe_solve(c11, c21.T)
        return Gaussian(new_mean, new_cov)


class Empirical(Distribution):
    """Empirical distribution backed by weighted samples."""

    def __init__(self, samples: ArrayLike, weights: ArrayLike | None = None) -> None:
        samples_array = np.asarray(samples, dtype=float)
        if samples_array.ndim == 1:
            samples_array = samples_array.reshape(-1, 1)
        elif samples_array.ndim != 2:
            raise ValueError("samples must be a 1-D or 2-D array")
        if samples_array.shape[0] == 0:
            raise ValueError("need at least one sample")
        self._samples: NDArray[np.float64] = samples_array
        if weights is None:
            weight_array = np.full(samples_array.shape[0], 1.0 / samples_array.shape[0])
        else:
            weight_array = np.asarray(weights, dtype=float)
        if weight_array.shape != (samples_array.shape[0],):
            raise ValueError("weights must have one entry per sample")
        if np.any(weight_array < 0):
            raise ValueError("weights must be non-negative")
        total = float(weight_array.sum())
        if total <= 0:
            raise ValueError("weights must sum to a positive value")
        self._weights: NDArray[np.float64] = weight_array / total

    def sample(self, n: int, rng: np.random.Generator | None = None) -> NDArray[np.float64]:
        rng = rng or np.random.default_rng()
        idx = rng.choice(self._samples.shape[0], size=n, replace=True, p=self._weights)
        return np.asarray(self._samples[idx], dtype=float)

    def samples(self) -> NDArray[np.float64]:
        return self._samples.copy()

    def weights(self) -> NDArray[np.float64]:
        return self._weights.copy()

    def mean(self) -> NDArray[np.float64]:
        return np.asarray((self._weights[:, None] * self._samples).sum(axis=0), dtype=float)

    def covariance(self) -> NDArray[np.float64]:
        mu = self.mean()
        diff = self._samples - mu
        return np.asarray((self._weights[:, None] * diff).T @ diff, dtype=float)

    def entropy(self) -> float:
        # Differential entropy estimated from the weighted sample covariance;
        # this is the maximum-entropy value consistent with the second moment.
        cov = nearest_psd(self.covariance())
        return gaussian_entropy(cov)

    def credible_interval(self, level: float = 0.95) -> NDArray[np.float64]:
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie in (0, 1)")
        tail = (1.0 - level) / 2.0
        order = np.argsort(self._samples, axis=0)
        out = np.zeros((self._samples.shape[1], 2))
        cum = np.cumsum(self._weights[order], axis=0)
        for d in range(self._samples.shape[1]):
            col = self._samples[order[:, d], d]
            c = cum[:, d]
            out[d, 0] = col[np.searchsorted(c, tail)]
            out[d, 1] = col[min(np.searchsorted(c, 1.0 - tail), col.size - 1)]
        return out


def from_samples(samples: ArrayLike, gaussian: bool = True) -> Distribution:
    """Convenience constructor used by learning routines."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim == 1:
        samples = samples.reshape(-1, 1)
    elif samples.ndim != 2:
        raise ValueError("samples must be a 1-D or 2-D array")
    if gaussian:
        if samples.shape[0] < 2:
            raise ValueError("a Gaussian fit needs at least two samples")
        cov = np.atleast_2d(np.cov(samples, rowvar=False))
        return Gaussian(samples.mean(axis=0), cov)
    return Empirical(samples)
