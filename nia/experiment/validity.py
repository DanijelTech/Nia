"""Active validity-boundary search for a mechanism.

The declared validity box is a claim.  This module probes it empirically:
points inside the box are predicted and observed, and the error is compared
with a normalized threshold.  Points outside the box are reported as refused,
never silently treated as valid.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from ..core.mechanism import Mechanism
from .discriminate import observe_point


@dataclass(frozen=True)
class ValidityProbe:
    variable: str
    value: float
    valid: bool | None
    error: float | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "value": self.value,
            "valid": self.valid,
            "error": self.error,
            "reason": self.reason,
        }


@dataclass
class ValidityBoundary:
    variable: str
    low_valid: float | None
    high_valid: float | None
    probes: list[ValidityProbe] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "low_valid": self.low_valid,
            "high_valid": self.high_valid,
            "probes": [probe.to_dict() for probe in self.probes],
            "notes": list(self.notes),
        }


def search_validity_boundary(
    mechanism: Mechanism,
    adapter: Any,
    variable: str,
    output: str,
    bounds: Mapping[str, tuple[float, float]],
    *,
    n_points: int = 9,
    threshold: float = 0.5,
    rng: np.random.Generator | None = None,
) -> ValidityBoundary:
    if adapter is None:
        raise ValueError("validity search requires an observation adapter")
    if variable not in bounds:
        raise KeyError(f"no bounds for variable {variable!r}")
    if n_points < 3:
        raise ValueError("n_points must be at least 3")
    if threshold <= 0.0:
        raise ValueError("threshold must be positive")
    rng = rng or np.random.default_rng(0)
    low, high = bounds[variable]
    span = high - low
    if span <= 0.0:
        raise ValueError(f"bounds for {variable!r} are empty")
    nominal = {name: 0.5 * (lower + upper)
               for name, (lower, upper) in bounds.items()}
    values = np.asarray(sorted({
        *np.linspace(low - 0.1 * span, high + 0.1 * span, n_points),
        float(low), float(high),
    }), dtype=float)
    batch = None
    try:
        batch = adapter.observe(300, rng)
    except Exception:
        batch = None
    scale = None
    if batch and output in batch:
        scale = float(np.std(np.asarray(batch[output], dtype=float)))
    probes: list[ValidityProbe] = []
    observed_values: list[float] = []
    for value in values:
        point = dict(nominal)
        point[variable] = float(value)
        result = mechanism.predict(point)
        if output not in result.values:
            probes.append(ValidityProbe(
                variable, float(value), False, None,
                "mechanism does not produce the output"))
            continue
        if not result.valid:
            probes.append(ValidityProbe(
                variable, float(value), False, None,
                "outside declared validity conditions"))
            continue
        observed = observe_point(adapter, point, output, rng=rng)
        if observed is None:
            probes.append(ValidityProbe(
                variable, float(value), None, None,
                "no observation near the design point"))
            continue
        observed_values.append(observed)
        predicted = float(result.values[output])
        local_scale = scale
        if local_scale is None or local_scale <= 0.0:
            local_scale = max(abs(observed), 1.0)
        error = abs(predicted - observed) / local_scale
        probes.append(ValidityProbe(
            variable, float(value), error <= threshold, error,
            "within threshold" if error <= threshold else "above threshold"))
    if scale is None and observed_values:
        scale = float(np.std(np.asarray(observed_values, dtype=float)))
    valid_indices = [index for index, probe in enumerate(probes)
                     if probe.valid is True]
    low_valid = high_valid = None
    if valid_indices:
        middle = min(valid_indices, key=lambda index: abs(
            probes[index].value - 0.5 * (low + high)))
        start = end = middle
        while start - 1 in valid_indices:
            start -= 1
        while end + 1 in valid_indices:
            end += 1
        low_valid = probes[start].value
        high_valid = probes[end].value
    notes: list[str] = []
    if not valid_indices:
        notes.append("no probe was both inside the declared box and within tolerance")
    if any(probe.valid is None for probe in probes):
        notes.append("some probes had no nearby observation")
    return ValidityBoundary(
        variable=variable, low_valid=low_valid, high_valid=high_valid,
        probes=probes, notes=notes)
