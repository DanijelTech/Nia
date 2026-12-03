"""Bayesian linear regression with an explicit epistemic/aleatoric split.

Known observation noise makes the posterior exact and lets NIA state *why*
it is uncertain: parameter uncertainty (epistemic, shrinks with data) versus
irreducible observation noise (aleatoric, does not).  The marginal likelihood
is provided for honest Bayesian model comparison.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..numerics import safe_inv, safe_solve
from ..uncertainty import Gaussian


class BayesianLinearRegression:
    def __init__(self, n_features: int, prior_mean: np.ndarray | None = None,
                 prior_cov: np.ndarray | None = None, noise_var: float = 1.0):
        if n_features <= 0:
            raise ValueError("n_features must be positive")
        if noise_var <= 0:
            raise ValueError("noise_var must be positive")
        self.n_features = int(n_features)
        self.noise_var = float(noise_var)
        mean = np.zeros(self.n_features) if prior_mean is None else np.asarray(prior_mean, dtype=float)
        if mean.ndim != 1 or mean.size != self.n_features:
            raise ValueError("prior_mean must have one entry per feature")
        cov = (np.eye(self.n_features) * 1e3 if prior_cov is None
               else np.asarray(prior_cov, dtype=float))
        if cov.shape != (self.n_features, self.n_features):
            raise ValueError("prior_cov must be square with one row per feature")
        self.prior_mean = mean
        self.prior_cov = cov
        self.posterior_mean = self.prior_mean.copy()
        self.posterior_cov = self.prior_cov.copy()
        self.n_observations = 0

    def _check_design(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if x.shape[1] != self.n_features:
            raise ValueError(
                f"design has {x.shape[1]} features, model expects {self.n_features}")
        return x

    def fit(self, x: np.ndarray, y: np.ndarray) -> "BayesianLinearRegression":
        x = self._check_design(x)
        y = np.asarray(y, dtype=float)
        if x.shape[0] != y.size:
            raise ValueError("x and y have inconsistent lengths")
        precision = safe_inv(self.prior_cov) + x.T @ x / self.noise_var
        cov = safe_inv(precision)
        self.posterior_cov = 0.5 * (cov + cov.T)
        self.posterior_mean = self.posterior_cov @ (
            safe_inv(self.prior_cov) @ self.prior_mean + x.T @ y / self.noise_var
        )
        self.n_observations = x.shape[0]
        return self

    def update(self, x_row: np.ndarray, y_value: float) -> "BayesianLinearRegression":
        """Sequential (online) posterior update with one observation."""
        x = np.asarray(x_row, dtype=float).reshape(-1)
        if x.size != self.n_features:
            raise ValueError(
                f"design has {x.size} features, model expects {self.n_features}")
        old_precision = safe_inv(self.posterior_cov)
        precision = old_precision + np.outer(x, x) / self.noise_var
        cov = safe_inv(precision)
        self.posterior_cov = 0.5 * (cov + cov.T)
        self.posterior_mean = self.posterior_cov @ (
            old_precision @ self.posterior_mean + x * y_value / self.noise_var
        )
        self.n_observations += 1
        return self

    def predict(self, x: np.ndarray) -> Gaussian:
        x = self._check_design(x)
        mean = x @ self.posterior_mean
        cov = self.noise_var * np.eye(x.shape[0]) + x @ self.posterior_cov @ x.T
        return Gaussian(mean, cov)

    def predictive_components(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (aleatoric, epistemic) predictive variances per row."""
        x = self._check_design(x)
        epistemic = np.einsum("ij,jk,ik->i", x, self.posterior_cov, x)
        aleatoric = np.full(x.shape[0], self.noise_var)
        return aleatoric, epistemic

    def log_evidence(self, x: np.ndarray, y: np.ndarray) -> float:
        """Log marginal likelihood of the data under the prior (model score)."""
        x = self._check_design(x)
        y = np.asarray(y, dtype=float)
        prior_pred_cov = self.noise_var * np.eye(x.shape[0]) + x @ self.prior_cov @ x.T
        resid = y - x @ self.prior_mean
        sign, logdet = np.linalg.slogdet(prior_pred_cov)
        if sign <= 0:
            return float("-inf")
        quad = float(resid @ safe_solve(prior_pred_cov, resid))
        n = y.size
        return float(-0.5 * (n * np.log(2 * np.pi) + logdet + quad))

    def sample_posterior(self, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        return rng.multivariate_normal(self.posterior_mean, self.posterior_cov, size=n)

    def to_dict(self) -> dict[str, Any]:
        return {"n_features": self.n_features, "noise_var": self.noise_var,
                "prior_mean": self.prior_mean.tolist(), "prior_cov": self.prior_cov.tolist(),
                "posterior_mean": self.posterior_mean.tolist(),
                "posterior_cov": self.posterior_cov.tolist(),
                "n_observations": self.n_observations}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "BayesianLinearRegression":
        model = BayesianLinearRegression(d["n_features"], np.asarray(d["prior_mean"]),
                                         np.asarray(d["prior_cov"]), d["noise_var"])
        model.posterior_mean = np.asarray(d["posterior_mean"])
        model.posterior_cov = np.asarray(d["posterior_cov"])
        model.n_observations = d["n_observations"]
        return model
