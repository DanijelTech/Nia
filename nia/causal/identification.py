"""Identification helpers: front-door sets, instruments and sensitivity bounds.

The graph algorithms implement the standard front-door and single-instrument
criteria.  The estimators are deliberately linear and explicit; they are
diagnostic tools, not a claim that every nonlinear effect is identified.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .graph import CausalGraph


def _validate_nodes(graph: CausalGraph, *nodes: str) -> None:
    known = set(graph.nodes)
    for node in nodes:
        if node not in known:
            raise KeyError(f"unknown node {node!r}")


def _directed_path_exists(graph: CausalGraph, start: str, end: str,
                          blocked: set[str]) -> bool:
    if start in blocked or end in blocked:
        return False
    stack = [start]
    visited = {start}
    while stack:
        current = stack.pop()
        for child in graph.children(current):
            if child in blocked:
                continue
            if child == end:
                return True
            if child not in visited:
                visited.add(child)
                stack.append(child)
    return False


def front_door_sets(graph: CausalGraph, cause: str, effect: str,
                    max_size: int | None = None) -> list[set[str]]:
    """Enumerate front-door adjustment sets by increasing size."""
    _validate_nodes(graph, cause, effect)
    candidates = sorted(graph.descendants({cause}) - {effect})
    if not candidates or not _directed_path_exists(graph, cause, effect, set()):
        return []
    limit = len(candidates) if max_size is None else min(max_size, len(candidates))
    found: list[set[str]] = []
    for size in range(1, limit + 1):
        for combination in combinations(candidates, size):
            mediators = set(combination)
            if _directed_path_exists(graph, cause, effect, mediators):
                continue
            if any(not graph.is_valid_adjustment(cause, mediator, set())
                   for mediator in mediators):
                continue
            if any(not graph.is_valid_adjustment(mediator, effect, {cause})
                   for mediator in mediators):
                continue
            found.append(mediators)
    return found


def instrumental_variables(graph: CausalGraph, cause: str,
                           effect: str) -> list[str]:
    """Return variables satisfying the graphical single-instrument criterion."""
    _validate_nodes(graph, cause, effect)
    descendants = graph.descendants({cause})
    instruments: list[str] = []
    for candidate in graph.nodes:
        if candidate in {cause, effect} or candidate in descendants:
            continue
        if graph.d_separated(candidate, cause, set()):
            continue
        if not graph.remove_out_edges(cause).d_separated(candidate, effect, set()):
            continue
        instruments.append(candidate)
    return instruments


def _linear_fit(y: np.ndarray, columns: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    design = np.column_stack([np.ones_like(y)] + columns)
    coefficient, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ coefficient
    dof = max(y.size - design.shape[1], 1)
    sigma2 = float(residual @ residual) / dof
    covariance = sigma2 * np.linalg.pinv(design.T @ design)
    return np.asarray(coefficient, dtype=float), np.asarray(covariance, dtype=float)


def front_door_effect_from_data(data: dict[str, np.ndarray], cause: str,
                                mediator: str, effect: str) -> tuple[float, float]:
    """Linear front-door estimator ``a * b`` with a delta-method standard error."""
    x = np.asarray(data[cause], dtype=float)
    m = np.asarray(data[mediator], dtype=float)
    y = np.asarray(data[effect], dtype=float)
    first, cov_first = _linear_fit(m, [x])
    second, cov_second = _linear_fit(y, [m, x])
    a = float(first[1])
    b = float(second[1])
    se_a = float(np.sqrt(max(cov_first[1, 1], 0.0)))
    se_b = float(np.sqrt(max(cov_second[1, 1], 0.0)))
    effect_value = a * b
    se = float(np.sqrt((b * se_a) ** 2 + (a * se_b) ** 2))
    return effect_value, se


def instrumental_variable_effect(data: dict[str, np.ndarray], instrument: str,
                                 cause: str, effect: str) -> tuple[float, float]:
    """Wald instrumental-variable estimator with a delta-method standard error."""
    z = np.asarray(data[instrument], dtype=float)
    x = np.asarray(data[cause], dtype=float)
    y = np.asarray(data[effect], dtype=float)
    first, cov_first = _linear_fit(y, [z])
    second, cov_second = _linear_fit(x, [z])
    beta_zy = float(first[1])
    beta_zx = float(second[1])
    if abs(beta_zx) < 1e-12:
        raise ValueError("instrument has no measurable effect on the cause")
    ratio = beta_zy / beta_zx
    se_zy = float(np.sqrt(max(cov_first[1, 1], 0.0)))
    se_zx = float(np.sqrt(max(cov_second[1, 1], 0.0)))
    se = abs(ratio) * float(np.sqrt((se_zy / beta_zy) ** 2 + (se_zx / beta_zx) ** 2)) \
        if abs(beta_zy) > 1e-12 else float("inf")
    return ratio, se


def linear_omitted_bias_bounds(effect: float, gamma_max: float,
                               delta_max: float) -> tuple[float, float]:
    """Bounds on a linear effect under an unmeasured confounder.

    ``gamma_max`` bounds the confounder's effect on the outcome and
    ``delta_max`` its effect on the treatment.  The omitted-variable bias is
    ``gamma * delta``, so the interval is ``effect +/- |gamma_max * delta_max|``.
    """
    if gamma_max < 0.0 or delta_max < 0.0:
        raise ValueError("sensitivity bounds must be non-negative")
    bias = abs(float(gamma_max) * float(delta_max))
    return float(effect) - bias, float(effect) + bias
