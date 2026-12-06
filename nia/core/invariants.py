"""Executable invariants and exchange symmetries.

An invariant is a scalar expression that stays constant across the declared
domain.  A symmetry is an exchange of two inputs that leaves every produced
output unchanged.  Both are data, not callables: they serialise with the
mechanism and remain checkable after reload.

The linear-invariant discovery uses the nullspace of the centred data matrix.
It finds conservation laws of the form ``sum(c_i * x_i) = const`` and rejects
trivial single-column constants.  It does not discover nonlinear invariants.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, combinations_with_replacement
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ..expression import Binary, Const, Expr, Unary, Var

if TYPE_CHECKING:
    from .mechanism import Mechanism


@dataclass(frozen=True)
class Invariant:
    id: str
    name: str
    expression: Expr
    target: float
    tolerance: float = 1e-6
    kind: str = "conservation"
    description: str = ""

    VALID_KINDS = frozenset({"conservation", "algebraic", "dimensional"})

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("invariant id must not be empty")
        if self.kind not in self.VALID_KINDS:
            raise ValueError(f"unknown invariant kind {self.kind!r}")
        if not np.isfinite(self.target):
            raise ValueError("invariant target must be finite")
        if self.tolerance <= 0.0:
            raise ValueError("invariant tolerance must be positive")
        if not self.expression.variables():
            raise ValueError("invariant expression must reference at least one variable")

    @property
    def variables(self) -> set[str]:
        return set(self.expression.variables())

    def residual(self, point: Mapping[str, float]) -> float:
        value = self.expression.evaluate(dict(point))
        return float(np.asarray(value).reshape(-1)[0]) - self.target

    def check(self, point: Mapping[str, float]) -> bool:
        return abs(self.residual(point)) <= self.tolerance

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "expression": self.expression.to_dict(),
            "target": self.target,
            "tolerance": self.tolerance,
            "kind": self.kind,
            "description": self.description,
        }

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> "Invariant":
        return Invariant(
            id=str(payload["id"]),
            name=str(payload["name"]),
            expression=Expr.from_dict(payload["expression"]),
            target=float(payload["target"]),
            tolerance=float(payload.get("tolerance", 1e-6)),
            kind=str(payload.get("kind", "conservation")),
            description=str(payload.get("description", "")),
        )


@dataclass(frozen=True)
class Symmetry:
    id: str
    left: str
    right: str
    tolerance: float = 1e-6
    description: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("symmetry id must not be empty")
        if self.left == self.right:
            raise ValueError("a symmetry must exchange two different variables")
        if self.tolerance <= 0.0:
            raise ValueError("symmetry tolerance must be positive")

    def check(self, mechanism: "Mechanism",
              point: Mapping[str, float]) -> bool:
        if self.left not in point or self.right not in point:
            return False
        swapped = dict(point)
        swapped[self.left] = float(point[self.right])
        swapped[self.right] = float(point[self.left])
        original = mechanism.predict(dict(point))
        exchanged = mechanism.predict(swapped)
        common = set(original.values) & set(exchanged.values)
        if not common:
            return False
        scale = max(
            max(abs(original.values[key]), abs(exchanged.values[key]))
            for key in common)
        scale = max(scale, 1.0)
        return all(
            abs(original.values[key] - exchanged.values[key])
            <= self.tolerance * scale
            for key in common)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "left": self.left,
            "right": self.right,
            "tolerance": self.tolerance,
            "description": self.description,
        }

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> "Symmetry":
        return Symmetry(
            id=str(payload["id"]),
            left=str(payload["left"]),
            right=str(payload["right"]),
            tolerance=float(payload.get("tolerance", 1e-6)),
            description=str(payload.get("description", "")),
        )


def _linear_expression(names: Sequence[str],
                       coefficients: np.ndarray) -> Expr:
    terms: list[Expr] = []
    for name, coefficient in zip(names, coefficients):
        value = float(coefficient)
        if abs(value) < 1e-12:
            continue
        if abs(value - 1.0) < 1e-12:
            terms.append(Var(name))
        elif abs(value + 1.0) < 1e-12:
            terms.append(Unary("neg", Var(name)))
        else:
            terms.append(Binary("mul", Const(value), Var(name)))
    if not terms:
        raise ValueError("linear invariant has no nonzero coefficients")
    expression = terms[0]
    for term in terms[1:]:
        expression = Binary("add", expression, term)
    return expression


def discover_linear_invariants(
    data: Mapping[str, np.ndarray],
    columns: Sequence[str] | None = None,
    *,
    tolerance: float = 1e-3,
    min_columns: int = 2,
) -> list[Invariant]:
    """Find linear conservation laws in tabular data.

    ``tolerance`` is relative to the largest column scale.  A vector is accepted
    only when its residual RMS is below the threshold and it involves at least
    ``min_columns`` variables; single-column constants are considered trivial.
    """
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    if min_columns < 2:
        raise ValueError("min_columns must be at least 2")
    names = list(columns) if columns is not None else list(data)
    if len(names) < min_columns:
        return []
    missing = [name for name in names if name not in data]
    if missing:
        raise KeyError(f"data lacks columns {missing}")
    matrix = np.column_stack([
        np.asarray(data[name], dtype=float) for name in names
    ])
    if matrix.ndim != 2 or matrix.shape[0] < 2:
        return []
    if not np.all(np.isfinite(matrix)):
        raise ValueError("invariant discovery requires finite data")
    mean = matrix.mean(axis=0)
    centered = matrix - mean
    scale = max(float(np.max(np.std(matrix, axis=0))), 1e-12)
    threshold = tolerance * scale * max(1.0, np.sqrt(matrix.shape[0]))
    _, singular, right = np.linalg.svd(centered, full_matrices=False)
    invariants: list[Invariant] = []
    seen: set[tuple[float, ...]] = set()
    for index, value in enumerate(singular):
        if value > threshold:
            continue
        coefficients = np.asarray(right[index], dtype=float)
        maximum = float(np.max(np.abs(coefficients)))
        if maximum < 1e-9:
            continue
        coefficients = coefficients / maximum
        nonzero = np.flatnonzero(np.abs(coefficients) > 1e-9)
        if nonzero.size < min_columns:
            continue
        if coefficients[nonzero[0]] < 0.0:
            coefficients = -coefficients
        key = tuple(round(float(coefficient), 9) for coefficient in coefficients)
        if key in seen:
            continue
        seen.add(key)
        residuals = centered @ coefficients
        rms = float(np.sqrt(np.mean(residuals ** 2)))
        if rms > threshold:
            continue
        target = float(mean @ coefficients)
        absolute_tolerance = max(tolerance * max(abs(target), scale), 1e-9)
        expression = _linear_expression(names, coefficients)
        invariants.append(Invariant(
            id=f"linear_invariant_{len(invariants)}",
            name="linear conservation invariant",
            expression=expression,
            target=target,
            tolerance=absolute_tolerance,
            kind="conservation",
            description=(
                "linear combination with residual RMS "
                f"{rms:.3g} and target {target:.6g}")))
    return invariants


def _monomial_expression(names: Sequence[str],
                         exponents: tuple[int, ...]) -> Expr:
    factors: list[Expr] = []
    for name, exponent in zip(names, exponents):
        if exponent == 0:
            continue
        factors.append(Var(name) if exponent == 1
                       else Binary("pow", Var(name), Const(float(exponent))))
    if not factors:
        raise ValueError("a monomial must use at least one variable")
    expression = factors[0]
    for factor in factors[1:]:
        expression = Binary("mul", expression, factor)
    return expression


def _monomial_values(matrix: np.ndarray,
                     exponents: tuple[int, ...]) -> np.ndarray:
    values = np.ones(matrix.shape[0])
    for index, exponent in enumerate(exponents):
        if exponent:
            values = values * matrix[:, index] ** exponent
    return values


def discover_polynomial_invariants(
    data: Mapping[str, np.ndarray],
    columns: Sequence[str] | None = None,
    *,
    degree: int = 2,
    tolerance: float = 1e-3,
    min_terms: int = 2,
) -> list[Invariant]:
    """Find polynomial conservation laws up to ``degree``.

    The monomial library is centred and its nullspace is searched exactly as in
    the linear case, but the columns are monomials instead of raw variables.
    This recovers invariants such as the harmonic-oscillator energy
    ``x^2 + v^2 = const`` that a purely linear search cannot see.  A candidate
    must involve at least two distinct variables and ``min_terms`` monomials;
    single-variable constants and trivial identities are rejected.
    """
    if degree < 1:
        raise ValueError("degree must be at least 1")
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    if min_terms < 2:
        raise ValueError("min_terms must be at least 2")
    names = list(columns) if columns is not None else list(data)
    if len(names) < 2:
        return []
    missing = [name for name in names if name not in data]
    if missing:
        raise KeyError(f"data lacks columns {missing}")
    matrix = np.column_stack([
        np.asarray(data[name], dtype=float) for name in names
    ])
    if matrix.ndim != 2 or matrix.shape[0] < 2:
        return []
    if not np.all(np.isfinite(matrix)):
        raise ValueError("invariant discovery requires finite data")
    exponent_tuples: list[tuple[int, ...]] = []
    for order in range(1, degree + 1):
        for combination in combinations_with_replacement(
                range(len(names)), order):
            counts = [0] * len(names)
            for index in combination:
                counts[index] += 1
            exponent_tuples.append(tuple(counts))
    monomials = np.column_stack([
        _monomial_values(matrix, exponents)
        for exponents in exponent_tuples
    ])
    if not np.all(np.isfinite(monomials)):
        raise ValueError("monomial library produced non-finite values")
    mean = monomials.mean(axis=0)
    centered = monomials - mean
    scale = max(float(np.max(np.std(monomials, axis=0))), 1e-12)
    threshold = tolerance * scale * max(1.0, np.sqrt(monomials.shape[0]))
    _, singular, right = np.linalg.svd(centered, full_matrices=False)
    invariants: list[Invariant] = []
    seen: set[tuple[float, ...]] = set()
    for index, value in enumerate(singular):
        if value > threshold:
            continue
        coefficients = np.asarray(right[index], dtype=float)
        maximum = float(np.max(np.abs(coefficients)))
        if maximum < 1e-9:
            continue
        coefficients = coefficients / maximum
        nonzero = np.flatnonzero(np.abs(coefficients) > 1e-9)
        if nonzero.size < min_terms:
            continue
        variables: set[str] = set()
        for coefficient_index in nonzero:
            exponents = exponent_tuples[int(coefficient_index)]
            variables.update(
                name for name, exponent in zip(names, exponents) if exponent)
        if len(variables) < 2:
            continue
        if coefficients[nonzero[0]] < 0.0:
            coefficients = -coefficients
        key = tuple(round(float(coefficient), 9) for coefficient in coefficients)
        if key in seen:
            continue
        seen.add(key)
        residuals = centered @ coefficients
        rms = float(np.sqrt(np.mean(residuals ** 2)))
        if rms > threshold:
            continue
        target = float(mean @ coefficients)
        terms: list[Expr] = []
        for coefficient, exponents in zip(coefficients, exponent_tuples):
            if abs(coefficient) < 1e-9:
                continue
            monomial = _monomial_expression(names, exponents)
            if abs(coefficient - 1.0) < 1e-12:
                terms.append(monomial)
            elif abs(coefficient + 1.0) < 1e-12:
                terms.append(Unary("neg", monomial))
            else:
                terms.append(Binary("mul", Const(float(coefficient)), monomial))
        expression = terms[0]
        for term in terms[1:]:
            expression = Binary("add", expression, term)
        absolute_tolerance = max(tolerance * max(abs(target), scale), 1e-9)
        invariants.append(Invariant(
            id=f"polynomial_invariant_{len(invariants)}",
            name="polynomial conservation invariant",
            expression=expression,
            target=target,
            tolerance=absolute_tolerance,
            kind="algebraic",
            description=(
                f"degree-{degree} polynomial invariant with residual RMS "
                f"{rms:.3g} and target {target:.6g}")))
    return invariants


def invariant_residuals(invariant: Invariant,
                        data: Mapping[str, np.ndarray]) -> np.ndarray:
    missing = sorted(invariant.variables - set(data))
    if missing:
        raise KeyError(f"data lacks invariant variables {missing}")
    values = invariant.expression.evaluate(dict(data))
    array = np.asarray(values, dtype=float)
    if array.ndim == 0:
        array = np.full(len(next(iter(data.values()))), float(array))
    return array - invariant.target


def discover_symmetries(
    mechanism: "Mechanism",
    data: Mapping[str, np.ndarray],
    *,
    pairs: Sequence[tuple[str, str]] | None = None,
    tolerance: float = 1e-3,
    min_rows: int = 3,
) -> list[Symmetry]:
    """Find input exchanges that leave every output unchanged on the data."""
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    if min_rows < 1:
        raise ValueError("min_rows must be positive")
    inputs = mechanism.external_inputs()
    if len(inputs) < 2:
        return []
    candidates = list(pairs) if pairs is not None else list(combinations(inputs, 2))
    rows = len(next(iter(data.values()))) if data else 0
    if rows < min_rows:
        return []
    symmetries: list[Symmetry] = []
    for left, right in candidates:
        if left == right or left not in inputs or right not in inputs:
            continue
        if left not in data or right not in data:
            continue
        compared = 0
        invariant = True
        for index in range(rows):
            point = {name: float(np.asarray(data[name])[index])
                     for name in inputs if name in data}
            if left not in point or right not in point:
                invariant = False
                break
            swapped = dict(point)
            swapped[left] = point[right]
            swapped[right] = point[left]
            try:
                original = mechanism.predict(point)
                exchanged = mechanism.predict(swapped)
            except ValueError:
                continue
            common = set(original.values) & set(exchanged.values)
            if not common:
                continue
            scale = max(
                max(abs(original.values[key]), abs(exchanged.values[key]))
                for key in common)
            scale = max(scale, 1.0)
            compared += 1
            if any(abs(original.values[key] - exchanged.values[key])
                   > tolerance * scale for key in common):
                invariant = False
                break
        if invariant and compared >= min_rows:
            symmetries.append(Symmetry(
                id=f"symmetry_{left}_{right}",
                left=left,
                right=right,
                tolerance=tolerance,
                description=(
                    f"exchanging {left!r} and {right!r} leaves the outputs "
                    f"unchanged on {compared} rows")))
    return symmetries
