"""Active experiment design by expected information gain.

An experiment is valuable only if its outcome can change NIA's beliefs.
These routines compute the mutual information between a candidate experiment's
outcome and the identity of the true hypothesis.  The Gaussian version is a
Monte-Carlo estimate of that mutual information; the discrete version is
exact; the linear-design version is the closed-form Gaussian entropy
reduction.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

from ..models.bayesian import BayesianLinearRegression


def _normalized(weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    if w.sum() <= 0:
        raise ValueError("weights must sum to a positive value")
    return np.asarray(w / w.sum(), dtype=float)


def mc_expected_information_gain(
    hypotheses: Sequence[Any],
    weights: np.ndarray,
    x: np.ndarray,
    n_samples: int = 4000,
    rng: np.random.Generator | None = None,
) -> float:
    """Monte-Carlo estimate of I(hypothesis ; outcome) at experiment ``x``."""
    rng = rng or np.random.default_rng(0)
    w = _normalized(weights)
    params = []
    for h in hypotheses:
        mu, var = h.predict(np.atleast_2d(x))
        params.append((float(np.ravel(mu)[0]), float(np.ravel(var)[0])))
    means = np.array([p[0] for p in params])
    sds = np.sqrt(np.clip([p[1] for p in params], 1e-12, None))
    log_w = np.full_like(w, -np.inf)
    positive = w > 0
    log_w[positive] = np.log(w[positive])
    total = 0.0
    for _ in range(n_samples):
        k = int(rng.choice(len(hypotheses), p=w))
        y = rng.normal(means[k], sds[k])
        log_joint = log_w + norm.logpdf(y, means, sds)
        total += float(norm.logpdf(y, means[k], sds[k]) - logsumexp(log_joint))
    return max(0.0, total / n_samples)


def expected_information_gain_discrete(
    hypotheses: Sequence[Any], weights: np.ndarray, x: np.ndarray
) -> float:
    """Exact I(hypothesis ; outcome) for finite outcome spaces."""
    w = _normalized(weights)
    probs = [np.asarray(h.prob(np.atleast_2d(x)), dtype=float)[0] for h in hypotheses]
    for p in probs:
        if abs(p.sum() - 1.0) > 1e-6:
            raise ValueError("each discrete hypothesis must return a probability vector")
    mixture = np.sum([wi * p for wi, p in zip(w, probs)], axis=0)
    mixture = np.clip(mixture, 1e-12, None)
    mixture = mixture / mixture.sum()
    h_mix = -float(np.sum(mixture * np.log(mixture)))
    h_cond = -float(sum(wi * np.sum(np.clip(p, 1e-12, None) * np.log(np.clip(p, 1e-12, None)))
                         for wi, p in zip(w, probs)))
    return max(0.0, h_mix - h_cond)


def select_experiment(
    candidates: Sequence[np.ndarray],
    hypotheses: Sequence[Any],
    weights: np.ndarray,
    n_samples: int = 2000,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, list[tuple[np.ndarray, float]]]:
    """Rank candidate experiments by Gaussian EIG; return the best and scores."""
    if not candidates:
        raise ValueError("need at least one candidate experiment")
    rng = rng or np.random.default_rng(0)
    points = [np.asarray(c, dtype=float) for c in candidates]
    scored = [(c, mc_expected_information_gain(hypotheses, weights, c, n_samples, rng))
              for c in points]
    scored.sort(key=lambda t: t[1], reverse=True)
    return scored[0][0], scored


def linear_design_information_gain(model: BayesianLinearRegression, x: np.ndarray) -> np.ndarray:
    """Closed-form EIG of observing y at design rows ``x`` for a linear model."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    quad = np.einsum("ij,jk,ik->i", x, model.posterior_cov, x)
    return np.asarray(0.5 * np.log1p(quad / model.noise_var), dtype=float)


def select_linear_design(
    candidates: np.ndarray, model: BayesianLinearRegression
) -> tuple[np.ndarray, np.ndarray]:
    """Return the highest-information design row and all gains."""
    candidates = np.atleast_2d(np.asarray(candidates, dtype=float))
    gains = linear_design_information_gain(model, candidates)
    return candidates[int(np.argmax(gains))], gains
