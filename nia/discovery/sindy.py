"""SINDy-style ODE discovery with sequential thresholded least squares.

The library contains monomials up to a chosen degree and, optionally, sine
terms for oscillatory systems.  Derivatives are estimated with central
differences on each trajectory segment, then a sparse coefficient matrix is
fitted by STLSQ.  The result can be converted directly into an executable
:class:`~nia.models.dynamical.ODEModel`.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import Any

import numpy as np

from ..expression import Binary, Const, Expr, Unary, Var
from ..models.dynamical import ODEModel


@dataclass
class SINDyModel:
    state_names: list[str]
    library_names: list[str]
    library_exprs: list[Expr]
    coefficients: np.ndarray
    threshold: float
    r2: dict[str, float]

    def coefficient(self, state: str, term: str) -> float:
        if state not in self.state_names:
            raise KeyError(f"unknown state {state!r}")
        if term not in self.library_names:
            raise KeyError(f"unknown library term {term!r}")
        return float(self.coefficients[self.state_names.index(state),
                                       self.library_names.index(term)])

    def predict_derivatives(self, states: dict[str, np.ndarray]
                            ) -> dict[str, np.ndarray]:
        matrix = _evaluate_library(self.library_exprs, states)
        return {state: np.asarray(matrix @ self.coefficients[i], dtype=float)
                for i, state in enumerate(self.state_names)}

    def to_odemodel(self) -> ODEModel:
        derivatives: dict[str, Expr] = {}
        for i, state in enumerate(self.state_names):
            terms: list[Expr] = []
            for j, coefficient in enumerate(self.coefficients[i]):
                if abs(float(coefficient)) <= self.threshold:
                    continue
                term = self.library_exprs[j]
                if isinstance(term, Const):
                    terms.append(Const(float(coefficient)))
                else:
                    terms.append(Binary("mul", Const(float(coefficient)), term))
            if not terms:
                derivatives[state] = Const(0.0)
            else:
                expression = terms[0]
                for term in terms[1:]:
                    expression = Binary("add", expression, term)
                derivatives[state] = expression
        return ODEModel(self.state_names, derivatives, [], {}, {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_names": list(self.state_names),
            "library_names": list(self.library_names),
            "coefficients": self.coefficients.tolist(),
            "threshold": self.threshold,
            "r2": dict(self.r2),
        }


def polynomial_library(state_names: list[str], degree: int = 2,
                       include_sin: bool = False) -> list[tuple[str, Expr]]:
    if degree < 1:
        raise ValueError("degree must be at least 1")
    terms: list[tuple[str, Expr]] = [("1", Const(1.0))]
    for name in state_names:
        terms.append((name, Var(name)))
    for order in range(2, degree + 1):
        for combination in combinations_with_replacement(state_names, order):
            expression: Expr = Var(combination[0])
            for name in combination[1:]:
                expression = Binary("mul", expression, Var(name))
            terms.append(("*".join(combination), expression))
    if include_sin:
        for name in state_names:
            terms.append((f"sin({name})", Unary("sin", Var(name))))
    return terms


def _evaluate_library(expressions: list[Expr],
                      states: dict[str, np.ndarray]) -> np.ndarray:
    n = next(iter(states.values())).size if states else 0
    columns: list[np.ndarray] = []
    for expression in expressions:
        values = np.asarray(expression.evaluate(states), dtype=float)
        if values.ndim == 0:
            values = np.full(n, float(values))
        columns.append(values)
    return np.column_stack(columns)


def _derivative(times: np.ndarray, values: np.ndarray) -> np.ndarray:
    if times.size < 3:
        raise ValueError("a trajectory needs at least three time points")
    return np.asarray(np.gradient(values, times), dtype=float)


def _stlsq(theta: np.ndarray, target: np.ndarray, threshold: float,
           max_iter: int) -> np.ndarray:
    coefficient, *_ = np.linalg.lstsq(theta, target, rcond=None)
    coefficient = np.asarray(coefficient, dtype=float)
    for _ in range(max_iter):
        small = np.abs(coefficient) < threshold
        if not np.any(small):
            break
        coefficient[small] = 0.0
        active = ~small
        if not np.any(active):
            break
        updated, *_ = np.linalg.lstsq(theta[:, active], target, rcond=None)
        updated = np.asarray(updated, dtype=float)
        if np.allclose(updated, coefficient[active]):
            coefficient[active] = updated
            break
        coefficient[active] = updated
    return coefficient


def sindy_from_segments(
    segments: list[tuple[np.ndarray, dict[str, np.ndarray]]],
    state_names: list[str],
    degree: int = 2,
    include_sin: bool = False,
    threshold: float = 0.1,
    max_iter: int = 10,
) -> SINDyModel:
    """Discover an ODE from one or more trajectory segments."""
    if not segments:
        raise ValueError("SINDy needs at least one trajectory segment")
    if threshold < 0.0:
        raise ValueError("threshold must be non-negative")
    library = polynomial_library(state_names, degree, include_sin)
    names = [name for name, _ in library]
    expressions = [expression for _, expression in library]
    theta_blocks: list[np.ndarray] = []
    derivative_blocks: list[list[np.ndarray]] = []
    for times, trajectories in segments:
        times = np.asarray(times, dtype=float)
        if times.ndim != 1 or times.size < 3:
            raise ValueError("each segment needs a one-dimensional time array")
        states = {name: np.asarray(trajectories[name], dtype=float)
                  for name in state_names}
        for name in state_names:
            if states[name].size != times.size:
                raise ValueError(f"trajectory {name!r} does not match time length")
        theta_blocks.append(_evaluate_library(expressions, states))
        derivative_blocks.append([_derivative(times, states[name])
                                  for name in state_names])
    theta = np.vstack(theta_blocks)
    derivatives = [np.concatenate([block[i] for block in derivative_blocks])
                   for i in range(len(state_names))]
    coefficients = np.zeros((len(state_names), len(expressions)))
    r2: dict[str, float] = {}
    for i, state in enumerate(state_names):
        coefficient = _stlsq(theta, derivatives[i], threshold, max_iter)
        coefficients[i] = coefficient
        residual = derivatives[i] - theta @ coefficient
        ss_res = float(residual @ residual)
        ss_tot = float(np.sum((derivatives[i] - derivatives[i].mean()) ** 2))
        r2[state] = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    return SINDyModel(state_names, names, expressions, coefficients, threshold, r2)


def sindy(
    times: np.ndarray,
    trajectories: dict[str, np.ndarray],
    state_names: list[str],
    degree: int = 2,
    include_sin: bool = False,
    threshold: float = 0.1,
    max_iter: int = 10,
) -> SINDyModel:
    """Discover an ODE from a single trajectory."""
    return sindy_from_segments(
        [(times, trajectories)], state_names, degree, include_sin,
        threshold, max_iter)
