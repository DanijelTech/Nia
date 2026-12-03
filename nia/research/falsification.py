"""Active falsification: search for inputs where a mechanism fails.

A model that is only checked on the data that produced it has not been
tested.  This module searches the validity region for the largest discrepancy
between a mechanism's prediction and the domain's reference law, using random
sampling followed by local hill-climbing around the worst candidates.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.mechanism import Mechanism


@dataclass
class Counterexample:
    inputs: dict[str, float]
    predicted: float
    actual: float
    relative_error: float

    @property
    def explanation(self) -> str:
        return (f"predicted {self.predicted:.6g} vs actual {self.actual:.6g} "
                f"at {self.inputs} (relative error {self.relative_error:.3g})")

    def to_dict(self) -> dict[str, Any]:
        return {"inputs": self.inputs, "predicted": self.predicted,
                "actual": self.actual, "relative_error": self.relative_error}


@dataclass
class FalsificationReport:
    counterexamples: list[Counterexample] = field(default_factory=list)
    max_relative_error: float = 0.0
    threshold: float = 0.05
    passed: bool = True
    explanation: str = ""
    relative_floor: float = 0.0
    error_scale: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "max_relative_error": self.max_relative_error,
                "threshold": self.threshold, "relative_floor": self.relative_floor,
                "error_scale": self.error_scale,
                "explanation": self.explanation,
                "counterexamples": [c.to_dict() for c in self.counterexamples]}


def _relative_error(pred: float, actual: float, floor: float = 0.0,
                    error_scale: float | None = None) -> float:
    if error_scale is not None:
        return abs(pred - actual) / error_scale
    return abs(pred - actual) / (abs(actual) + floor + 1e-12)


def falsify(
    mechanism: Mechanism,
    domain: Any,
    output: str | None = None,
    n_candidates: int = 2000,
    n_local: int = 10,
    local_steps: int = 25,
    threshold: float = 0.05,
    rng: np.random.Generator | None = None,
) -> FalsificationReport:
    """Search the input domain for counterexamples to a mechanism."""
    rng = rng or np.random.default_rng(0)
    output = output or domain.output
    inputs = domain.inputs
    bounds = domain.bounds

    def evaluate(point: dict[str, float]) -> tuple[float, float, float] | None:
        result = mechanism.predict(point)
        if output not in result.values or not result.valid:
            return None
        pred = float(result.values[output])
        actual = float(domain.predict_true({k: np.array([point[k]]) for k in inputs})[0])
        return pred, actual, _relative_error(pred, actual)

    points = [{k: float(rng.uniform(*bounds[k])) for k in inputs} for _ in range(n_candidates)]
    scored = []
    skipped = 0
    for p in points:
        evaluated = evaluate(p)
        if evaluated is None:
            skipped += 1
            continue
        pred, actual, err = evaluated
        scored.append((err, p, pred, actual))
    if not scored:
        return FalsificationReport(
            [], float("inf"), threshold, False,
            f"no sampled point was inside the mechanism's validity region ({skipped} skipped)")
    scored.sort(key=lambda t: t[0], reverse=True)

    for err0, seed, _, _ in scored[: max(1, min(n_local, len(scored)))]:
        current = dict(seed)
        current_err = err0
        for _ in range(local_steps):
            step = {k: float(rng.normal(0, 0.1 * (bounds[k][1] - bounds[k][0]))) for k in inputs}
            candidate = {k: float(np.clip(current[k] + step[k], *bounds[k])) for k in inputs}
            evaluated = evaluate(candidate)
            if evaluated is None:
                skipped += 1
                continue
            pred, actual, err = evaluated
            if err > current_err:
                current, current_err = candidate, err
        if current_err > err0:
            evaluated = evaluate(current)
            if evaluated is not None:
                pred, actual, err = evaluated
                scored.append((err, current, pred, actual))

    scored.sort(key=lambda t: t[0], reverse=True)
    counterexamples = [Counterexample(p, pred, actual, err)
                       for err, p, pred, actual in scored[:10] if err > threshold]
    max_err = float(scored[0][0])
    passed = max_err <= threshold
    if passed:
        explanation = "no counterexample exceeded the tolerance"
    else:
        explanation = (f"mechanism fails at {len(counterexamples)} sampled point(s); "
                       f"worst relative error {max_err:.3g} exceeds {threshold:g}")
    if skipped:
        explanation += f" ({skipped} sampled point(s) skipped as invalid)"
    return FalsificationReport(counterexamples, max_err, threshold, passed, explanation)


def falsify_against_data(
    mechanism: Mechanism, data: dict[str, np.ndarray], output: str,
    threshold: float = 0.05, relative_floor: float = 0.0,
    error_scale: float | None = None,
) -> FalsificationReport:
    """Check a mechanism against a tabular dataset without a reference law."""
    if relative_floor < 0.0:
        raise ValueError("relative_floor must be non-negative")
    if error_scale is not None and error_scale <= 0.0:
        raise ValueError("error_scale must be positive")
    if error_scale is not None and relative_floor != 0.0:
        raise ValueError("use either error_scale or relative_floor, not both")
    n = len(data[output])
    scored = []
    skipped = 0
    for i in range(n):
        inputs = {k: float(v[i]) for k, v in data.items() if k != output}
        result = mechanism.predict(inputs)
        if output not in result.values or not result.valid:
            skipped += 1
            continue
        pred = float(result.values[output])
        actual = float(data[output][i])
        scored.append((_relative_error(pred, actual, relative_floor, error_scale),
                       inputs, pred, actual))
    if not scored:
        return FalsificationReport(
            [], float("inf"), threshold, False,
            f"no data row was inside the mechanism's validity region ({skipped} skipped)",
            relative_floor, error_scale)
    scored.sort(key=lambda t: t[0], reverse=True)
    counterexamples = [Counterexample(p, pred, actual, err)
                       for err, p, pred, actual in scored[:10] if err > threshold]
    max_err = float(scored[0][0])
    explanation = "data-based falsification"
    if skipped:
        explanation += f" ({skipped} row(s) skipped as invalid)"
    return FalsificationReport(counterexamples, max_err, threshold,
                               max_err <= threshold, explanation, relative_floor,
                               error_scale)
