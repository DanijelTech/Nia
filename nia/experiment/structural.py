"""Structural experiment design: distinguish mechanisms, not only parameters.

Each candidate mechanism defines a predictive distribution at a design point
(parameter uncertainty propagated through the law).  The expected information
gain is computed over the discrete hypothesis set: how much would observing the
outcome reduce uncertainty about *which mechanism* is true?

This is deliberately different from parameter EIG.  A point where two laws
agree is uninformative even if it is optimal for estimating a shared constant.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from ..core.mechanism import Mechanism


@dataclass(frozen=True)
class DesignPoint:
    point: dict[str, float]
    expected_information_gain: float
    disagreement: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "point": dict(self.point),
            "expected_information_gain": self.expected_information_gain,
            "disagreement": self.disagreement,
        }


@dataclass
class DiscriminationPlan:
    hypotheses: dict[str, float]
    points: list[DesignPoint] = field(default_factory=list)
    prior_entropy: float = 0.0
    expected_posterior_entropy: float | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypotheses": dict(self.hypotheses),
            "points": [point.to_dict() for point in self.points],
            "prior_entropy": self.prior_entropy,
            "expected_posterior_entropy": self.expected_posterior_entropy,
            "notes": list(self.notes),
        }


def predictive_samples(
    mechanism: Mechanism,
    point: Mapping[str, float],
    output: str,
    *,
    n_samples: int = 128,
    rng: np.random.Generator | None = None,
) -> np.ndarray | None:
    """Sample the mechanism's predictive distribution at one point."""
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if output not in mechanism.algebraic_outputs():
        return None
    rng = rng or np.random.default_rng(0)
    laws = [law for law in mechanism.laws
            if law.kind == "algebraic" and output in law.outputs]
    if not laws:
        return None
    law = laws[0]
    values: list[float] = []
    if not law.params:
        try:
            available, _ = mechanism._run_laws(dict(point))
        except ValueError:
            return None
        if output not in available:
            return None
        values = [float(available[output])] * n_samples
    else:
        sampled = {
            name: np.asarray(distribution.sample(n_samples, rng),
                             dtype=float).reshape(-1)
            for name, distribution in law.params.items()
        }
        for index in range(n_samples):
            overrides = {
                (law.name, name): float(values[min(index, values.size - 1)])
                for name, values in sampled.items()
            }
            try:
                available, _ = mechanism._run_laws(dict(point), overrides)
            except ValueError:
                return None
            if output not in available:
                return None
            values.append(float(available[output]))
    samples = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(samples)):
        return None
    if mechanism.residual_sd > 0.0:
        samples = samples + rng.normal(
            0.0, mechanism.residual_sd, size=samples.size)
    return samples


def predictive_moments(
    mechanism: Mechanism,
    point: Mapping[str, float],
    output: str,
    *,
    n_samples: int = 128,
    rng: np.random.Generator | None = None,
) -> tuple[float, float] | None:
    samples = predictive_samples(
        mechanism, point, output, n_samples=n_samples, rng=rng)
    if samples is None or samples.size == 0:
        return None
    return float(np.mean(samples)), float(np.std(samples))


def standardized_disagreement(
    left: tuple[float, float], right: tuple[float, float],
) -> float:
    mean_left, sd_left = left
    mean_right, sd_right = right
    scale = np.sqrt(sd_left ** 2 + sd_right ** 2 + 1e-12)
    return float(abs(mean_left - mean_right) / scale)


def _log_likelihood(value: float, moments: tuple[float, float]) -> float:
    mean, sd = moments
    sd = max(float(sd), 1e-9)
    return float(-0.5 * ((value - mean) / sd) ** 2
                 - np.log(sd) - 0.5 * np.log(2.0 * np.pi))


def _normalized_priors(mechanisms: Sequence[Mechanism],
                       priors: Mapping[str, float] | None) -> dict[str, float]:
    if not mechanisms:
        raise ValueError("at least one mechanism is required")
    if priors is None:
        weight = 1.0 / len(mechanisms)
        return {mechanism.id: weight for mechanism in mechanisms}
    result = {mechanism.id: float(priors.get(mechanism.id, 0.0))
              for mechanism in mechanisms}
    total = sum(result.values())
    if total <= 0.0:
        raise ValueError("priors must have positive total mass")
    return {key: value / total for key, value in result.items()}


def posterior_over_hypotheses(
    mechanisms: Sequence[Mechanism],
    observations: Sequence[Mapping[str, float]],
    output: str,
    *,
    priors: Mapping[str, float] | None = None,
    n_samples: int = 128,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Posterior over mechanisms after a sequence of observations."""
    if not observations:
        return _normalized_priors(mechanisms, priors)
    rng = rng or np.random.default_rng(0)
    log_posterior: dict[str, float] = {}
    for mechanism in mechanisms:
        log_likelihood = 0.0
        possible = True
        for observation in observations:
            inputs = {name: float(value) for name, value in observation.items()
                      if name != output}
            moments = predictive_moments(
                mechanism, inputs, output, n_samples=n_samples, rng=rng)
            if moments is None:
                possible = False
                break
            log_likelihood += _log_likelihood(float(observation[output]), moments)
        log_posterior[mechanism.id] = log_likelihood if possible else -np.inf
    finite = {key: value for key, value in log_posterior.items()
              if np.isfinite(value)}
    if not finite:
        return _normalized_priors(mechanisms, priors)
    maximum = max(finite.values())
    weights = {key: np.exp(value - maximum) for key, value in finite.items()}
    total = sum(weights.values())
    posterior = {mechanism.id: 0.0 for mechanism in mechanisms}
    for key, weight in weights.items():
        posterior[key] = float(weight / total)
    return posterior


def structural_information_gain(
    mechanisms: Sequence[Mechanism],
    point: Mapping[str, float],
    output: str,
    *,
    priors: Mapping[str, float] | None = None,
    n_samples: int = 128,
    rng: np.random.Generator | None = None,
) -> float | None:
    """Expected reduction in hypothesis entropy at one design point."""
    if len(mechanisms) < 2:
        return 0.0
    rng = rng or np.random.default_rng(0)
    prior = _normalized_priors(mechanisms, priors)
    prior_entropy = -sum(value * np.log(value) for value in prior.values()
                         if value > 0.0)
    moments: dict[str, tuple[float, float]] = {}
    samples: dict[str, np.ndarray] = {}
    for mechanism in mechanisms:
        value = predictive_moments(
            mechanism, point, output, n_samples=n_samples, rng=rng)
        if value is None:
            return None
        moments[mechanism.id] = value
        sample = predictive_samples(
            mechanism, point, output, n_samples=n_samples, rng=rng)
        if sample is None:
            return None
        samples[mechanism.id] = sample
    expected_entropy = 0.0
    for hypothesis in mechanisms:
        entropy_sum = 0.0
        outcomes = samples[hypothesis.id]
        for outcome in outcomes:
            log_weights = {
                other.id: np.log(max(prior[other.id], 1e-300))
                + _log_likelihood(float(outcome), moments[other.id])
                for other in mechanisms
            }
            maximum = max(log_weights.values())
            weights = {key: np.exp(value - maximum)
                       for key, value in log_weights.items()}
            total = sum(weights.values())
            posterior = {key: value / total for key, value in weights.items()}
            entropy_sum += -sum(value * np.log(value)
                                for value in posterior.values() if value > 0.0)
        expected_entropy += prior[hypothesis.id] * entropy_sum / outcomes.size
    return float(max(prior_entropy - expected_entropy, 0.0))


def shared_input_bounds(
    mechanisms: Sequence[Mechanism],
    inputs: Sequence[str] | None = None,
) -> dict[str, tuple[float, float]] | None:
    """Intersect declared range conditions across mechanisms.

    Returns ``None`` when any required input lacks an explicit range; the
    designer never fabricates a validity box.
    """
    if not mechanisms:
        return None
    names = list(inputs) if inputs is not None else sorted(
        set.intersection(*(set(mechanism.external_inputs())
                           for mechanism in mechanisms)))
    bounds: dict[str, tuple[float, float]] = {}
    for name in names:
        lows: list[float] = []
        highs: list[float] = []
        for mechanism in mechanisms:
            condition = next(
                (condition for condition in mechanism.validity_conditions
                 if condition.variable == name and condition.kind == "range"
                 and condition.low is not None and condition.high is not None),
                None)
            if condition is None:
                return None
            low_value = condition.low
            high_value = condition.high
            assert low_value is not None and high_value is not None
            lows.append(float(low_value))
            highs.append(float(high_value))
        low = max(lows)
        high = min(highs)
        if low >= high:
            return None
        bounds[name] = (low, high)
    return bounds


def design_discrimination(
    mechanisms: Sequence[Mechanism],
    bounds: Mapping[str, tuple[float, float]],
    output: str,
    *,
    n_candidates: int = 256,
    n_samples: int = 128,
    priors: Mapping[str, float] | None = None,
    top_k: int = 5,
    rng: np.random.Generator | None = None,
) -> DiscriminationPlan:
    """Rank design points by structural expected information gain."""
    if len(mechanisms) < 2:
        raise ValueError("discrimination needs at least two mechanisms")
    if n_candidates < 1:
        raise ValueError("n_candidates must be positive")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    rng = rng or np.random.default_rng(0)
    names = list(bounds)
    if not names:
        raise ValueError("bounds must not be empty")
    for name, (low, high) in bounds.items():
        if high <= low:
            raise ValueError(f"bounds for {name!r} are empty")
    prior = _normalized_priors(mechanisms, priors)
    prior_entropy = -sum(value * np.log(value)
                         for value in prior.values() if value > 0.0)
    candidates: list[dict[str, float]] = []
    for _ in range(n_candidates):
        candidates.append({
            name: float(rng.uniform(low, high))
            for name, (low, high) in bounds.items()
        })
    for name, (low, high) in bounds.items():
        for value in (low, 0.5 * (low + high), high):
            point = {other: 0.5 * (bounds[other][0] + bounds[other][1])
                     for other in names}
            point[name] = float(value)
            candidates.append(point)
    scored: list[DesignPoint] = []
    seen: set[tuple[float, ...]] = set()
    for point in candidates:
        key = tuple(round(point[name], 12) for name in names)
        if key in seen:
            continue
        seen.add(key)
        gain = structural_information_gain(
            mechanisms, point, output, priors=prior,
            n_samples=n_samples, rng=rng)
        if gain is None:
            continue
        moments: list[tuple[float, float]] = []
        for mechanism in mechanisms:
            moment = predictive_moments(
                mechanism, point, output, n_samples=n_samples, rng=rng)
            if moment is None:
                break
            moments.append(moment)
        if len(moments) != len(mechanisms):
            continue
        disagreement = float(np.mean([
            standardized_disagreement(moments[i], moments[j])
            for i in range(len(moments))
            for j in range(i + 1, len(moments))
        ]))
        scored.append(DesignPoint(point, gain, disagreement))
    scored.sort(key=lambda item: item.expected_information_gain, reverse=True)
    best = scored[:top_k]
    expected_posterior = (prior_entropy - best[0].expected_information_gain
                          if best else None)
    notes: list[str] = []
    if not scored:
        notes.append("no candidate point could be evaluated by every mechanism")
    return DiscriminationPlan(
        hypotheses=prior,
        points=best,
        prior_entropy=float(prior_entropy),
        expected_posterior_entropy=expected_posterior,
        notes=notes,
    )
