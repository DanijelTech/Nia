"""Sequential discrimination between competing mechanisms.

The designer picks the structural-EIG point, asks the adapter for an outcome,
updates the posterior over mechanisms and stops when one hypothesis dominates
or the experiment budget is exhausted.  It does not invent an observation: an
observational adapter that cannot supply a nearby row yields no update.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from ..core.mechanism import Mechanism
from .structural import (
    DiscriminationPlan, design_discrimination, posterior_over_hypotheses,
)


@dataclass
class ExperimentRecord:
    point: dict[str, float]
    observed: float
    posterior: dict[str, float]
    expected_information_gain: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "point": dict(self.point),
            "observed": self.observed,
            "posterior": dict(self.posterior),
            "expected_information_gain": self.expected_information_gain,
        }


@dataclass
class DiscriminationResult:
    winner_id: str | None
    posterior: dict[str, float]
    experiments: list[ExperimentRecord] = field(default_factory=list)
    stopped_because: str = "max_experiments"
    plan: DiscriminationPlan | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "winner_id": self.winner_id,
            "posterior": dict(self.posterior),
            "experiments": [experiment.to_dict()
                            for experiment in self.experiments],
            "stopped_because": self.stopped_because,
            "plan": None if self.plan is None else self.plan.to_dict(),
        }


def observe_point(
    adapter: Any,
    point: Mapping[str, float],
    output: str,
    *,
    rng: np.random.Generator | None = None,
    n_observations: int = 300,
    max_standardized_distance: float = 2.0,
) -> float | None:
    """Observe one design point through an interventional or historical adapter."""
    rng = rng or np.random.default_rng(0)
    if adapter.can_intervene:
        try:
            observed = adapter.run(dict(point))
        except Exception:
            return None
        if output not in observed:
            return None
        value = float(observed[output])
        return value if np.isfinite(value) else None
    try:
        batch = adapter.observe(n_observations, rng)
    except Exception:
        return None
    if not batch or output not in batch:
        return None
    lengths = {len(np.asarray(values)) for values in batch.values()}
    if len(lengths) != 1 or not lengths or lengths.pop() == 0:
        return None
    distances = []
    for name, value in point.items():
        if name not in batch:
            return None
        values = np.asarray(batch[name], dtype=float)
        scale = float(np.std(values))
        if scale <= 0.0:
            scale = 1.0
        distances.append(np.abs((values - float(value)) / scale))
    distance = np.max(np.column_stack(distances), axis=1)
    index = int(np.argmin(distance))
    if distance[index] > max_standardized_distance:
        return None
    value = float(np.asarray(batch[output], dtype=float)[index])
    return value if np.isfinite(value) else None


def discriminate(
    mechanisms: Sequence[Mechanism],
    adapter: Any,
    bounds: Mapping[str, tuple[float, float]],
    output: str,
    *,
    n_candidates: int = 256,
    n_samples: int = 128,
    max_experiments: int = 8,
    target_posterior: float = 0.95,
    priors: Mapping[str, float] | None = None,
    rng: np.random.Generator | None = None,
) -> DiscriminationResult:
    if len(mechanisms) < 2:
        raise ValueError("discrimination needs at least two mechanisms")
    if max_experiments < 1:
        raise ValueError("max_experiments must be positive")
    if not 0.5 < target_posterior < 1.0:
        raise ValueError("target_posterior must lie in (0.5, 1)")
    rng = rng or np.random.default_rng(0)
    plan = design_discrimination(
        mechanisms, bounds, output, n_candidates=n_candidates,
        n_samples=n_samples, priors=priors, top_k=max_experiments, rng=rng)
    if not plan.points:
        return DiscriminationResult(
            winner_id=None, posterior=plan.hypotheses, plan=plan,
            stopped_because="no_design_point")
    posterior = dict(plan.hypotheses)
    observations: list[dict[str, float]] = []
    experiments: list[ExperimentRecord] = []
    used: set[tuple[float, ...]] = set()
    reason = "max_experiments"
    for step in range(max_experiments):
        step_plan = design_discrimination(
            mechanisms, bounds, output, n_candidates=n_candidates,
            n_samples=n_samples, priors=posterior,
            top_k=max_experiments, rng=rng)
        point = None
        gain = 0.0
        for candidate in step_plan.points:
            key = tuple(round(candidate.point[name], 12)
                        for name in sorted(candidate.point))
            if key in used:
                continue
            point = dict(candidate.point)
            gain = candidate.expected_information_gain
            used.add(key)
            break
        if point is None:
            reason = "no_unused_design_point"
            break
        observed = observe_point(adapter, point, output, rng=rng)
        if observed is None:
            continue
        observations.append({**point, output: observed})
        posterior = posterior_over_hypotheses(
            mechanisms, observations, output, priors=plan.hypotheses,
            n_samples=n_samples, rng=rng)
        experiments.append(ExperimentRecord(
            point=point, observed=observed, posterior=dict(posterior),
            expected_information_gain=gain))
        if max(posterior.values()) >= target_posterior:
            reason = "posterior_reached"
            break
    winner = (max(posterior, key=lambda key: posterior[key])
              if posterior else None)
    return DiscriminationResult(
        winner_id=winner, posterior=posterior, experiments=experiments,
        stopped_because=reason, plan=plan)
