"""Explicit competing hypotheses and Bayesian model comparison.

NIA must hold *several* explanations at once and let evidence decide between
them, rather than committing to the first model that fits.  A hypothesis is a
predictive distribution; the hypothesis set turns likelihoods into posterior
weights and Bayes factors.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.stats import norm


@dataclass
class GaussianHypothesis:
    """A hypothesis whose predictive distribution is Gaussian."""

    name: str
    predict: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
    prior: float = 1.0

    def log_likelihood(self, x: np.ndarray, y: np.ndarray) -> float:
        mu, var = self.predict(np.atleast_2d(x))
        sd = np.sqrt(np.clip(var, 1e-12, None))
        return float(np.sum(norm.logpdf(np.asarray(y, dtype=float), mu, sd)))


@dataclass
class DiscreteHypothesis:
    """A hypothesis over a finite outcome set."""

    name: str
    outcomes: list[Any]
    prob: Callable[[np.ndarray], np.ndarray]
    prior: float = 1.0

    def log_likelihood(self, x: np.ndarray, y: np.ndarray) -> float:
        probs = np.asarray(self.prob(np.atleast_2d(x)), dtype=float)
        index = {o: i for i, o in enumerate(self.outcomes)}
        total = 0.0
        for row, obs in zip(probs, y):
            total += float(np.log(max(row[index[obs]], 1e-12)))
        return total


class HypothesisSet:
    def __init__(self, hypotheses: list[Any]) -> None:
        if not hypotheses:
            raise ValueError("need at least one hypothesis")
        self.hypotheses = hypotheses

    def priors(self) -> np.ndarray:
        p = np.array([h.prior for h in self.hypotheses], dtype=float)
        if np.any(p < 0) or p.sum() <= 0:
            raise ValueError("priors must be non-negative and sum to a positive value")
        return np.asarray(p / p.sum(), dtype=float)

    def log_likelihoods(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.array([h.log_likelihood(x, y) for h in self.hypotheses])

    def posterior(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        log_post = np.log(self.priors()) + self.log_likelihoods(x, y)
        m = np.max(log_post)
        w = np.exp(log_post - m)
        return np.asarray(w / w.sum(), dtype=float)

    def log_evidence(self, x: np.ndarray, y: np.ndarray) -> float:
        log_terms = np.log(self.priors()) + self.log_likelihoods(x, y)
        m = np.max(log_terms)
        return float(m + np.log(np.sum(np.exp(log_terms - m))))

    def bayes_factor(self, i: int, j: int, x: np.ndarray, y: np.ndarray) -> float:
        """Marginal-likelihood ratio p(y|H_i) / p(y|H_j), priors included."""
        ll = self.log_likelihoods(x, y)
        priors = self.priors()
        if priors[i] <= 0.0 or priors[j] <= 0.0:
            raise ValueError("Bayes factors are undefined for a zero-prior hypothesis")
        return float(np.exp(ll[i] - ll[j]) * priors[i] / priors[j])

    def best(self, x: np.ndarray, y: np.ndarray) -> tuple[str, float]:
        post = self.posterior(x, y)
        k = int(np.argmax(post))
        return self.hypotheses[k].name, float(post[k])

    def summary(self, x: np.ndarray, y: np.ndarray) -> list[dict[str, Any]]:
        post = self.posterior(x, y)
        ll = self.log_likelihoods(x, y)
        return [{"name": h.name, "posterior": float(p), "log_likelihood": float(l)}
                for h, p, l in zip(self.hypotheses, post, ll)]
