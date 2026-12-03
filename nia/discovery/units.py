"""Dimensional analysis for symbolic laws.

Units are represented as exponents over seven base dimensions.  Addition and
subtraction require identical dimensions, multiplication and division combine
them, and transcendental functions require dimensionless arguments.  The
checker is deliberately strict: an inconsistent law is rejected instead of
being fitted and reported as if it were physically meaningful.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from ..expression import Binary, Const, Expr, Param, Unary, Var

_NAMES = ("length", "mass", "time", "temperature", "amount", "current", "luminous")
_DIMENSIONLESS = (0.0,) * len(_NAMES)


class UnitError(ValueError):
    """Raised when an expression is dimensionally inconsistent."""


@dataclass(frozen=True)
class Unit:
    dimensions: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.dimensions) != len(_NAMES):
            raise ValueError(f"unit needs {len(_NAMES)} dimensions")
        normalized = tuple(0.0 if abs(float(value)) < 1e-12 else round(float(value), 9)
                           for value in self.dimensions)
        object.__setattr__(self, "dimensions", normalized)

    def __mul__(self, other: "Unit") -> "Unit":
        return Unit(tuple(a + b for a, b in zip(self.dimensions, other.dimensions)))

    def __truediv__(self, other: "Unit") -> "Unit":
        return Unit(tuple(a - b for a, b in zip(self.dimensions, other.dimensions)))

    def __pow__(self, exponent: float) -> "Unit":
        if not isinstance(exponent, (int, float)):
            raise UnitError("unit exponent must be numeric")
        return Unit(tuple(a * float(exponent) for a in self.dimensions))

    def is_dimensionless(self) -> bool:
        return all(abs(a) < 1e-12 for a in self.dimensions)

    def __str__(self) -> str:
        parts = [f"{name}^{value:g}" for name, value in zip(_NAMES, self.dimensions)
                 if abs(value) > 1e-12]
        return " * ".join(parts) if parts else "dimensionless"


DIMENSIONLESS = Unit(_DIMENSIONLESS)
METRE = Unit((1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
KILOGRAM = Unit((0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
SECOND = Unit((0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0))
KELVIN = Unit((0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0))
MOLE = Unit((0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0))
AMPERE = Unit((0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0))
CANDELA = Unit((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
HERTZ = SECOND ** -1
NEWTON = KILOGRAM * METRE / (SECOND ** 2)
JOULE = NEWTON * METRE
WATT = JOULE / SECOND
PASCAL = NEWTON / (METRE ** 2)
COULOMB = AMPERE * SECOND
VOLT = WATT / AMPERE
OHM = VOLT / AMPERE
FARAD = COULOMB / VOLT

_NAMED: dict[str, Unit] = {
    "1": DIMENSIONLESS,
    "dimensionless": DIMENSIONLESS,
    "rad": DIMENSIONLESS,
    "radian": DIMENSIONLESS,
    "m": METRE,
    "metre": METRE,
    "meter": METRE,
    "kg": KILOGRAM,
    "kilogram": KILOGRAM,
    "s": SECOND,
    "second": SECOND,
    "K": KELVIN,
    "kelvin": KELVIN,
    "mol": MOLE,
    "mole": MOLE,
    "A": AMPERE,
    "ampere": AMPERE,
    "cd": CANDELA,
    "candela": CANDELA,
    "Hz": HERTZ,
    "N": NEWTON,
    "newton": NEWTON,
    "J": JOULE,
    "joule": JOULE,
    "W": WATT,
    "watt": WATT,
    "Pa": PASCAL,
    "pascal": PASCAL,
    "C": COULOMB,
    "coulomb": COULOMB,
    "V": VOLT,
    "volt": VOLT,
    "ohm": OHM,
    "F": FARAD,
    "farad": FARAD,
}

_TOKEN = re.compile(r"[A-Za-z_]+|\d+(?:\.\d+)?|\*\*|\*|/|\^|\(|\)|-")


def parse_unit(text: str) -> Unit:
    """Parse a compact unit string such as ``kg*m/s^2`` or ``J/(K)``."""
    tokens = _TOKEN.findall(text.replace(" ", ""))
    if not tokens:
        raise UnitError(f"empty unit string {text!r}")
    value, position = _parse_expression(tokens, 0)
    if position != len(tokens):
        raise UnitError(f"unexpected token {tokens[position]!r} in unit {text!r}")
    return value


def _parse_expression(tokens: list[str], position: int) -> tuple[Unit, int]:
    value, position = _parse_factor(tokens, position)
    while position < len(tokens) and tokens[position] in {"*", "/"}:
        operator = tokens[position]
        right, position = _parse_factor(tokens, position + 1)
        value = value * right if operator == "*" else value / right
    return value, position


def _parse_factor(tokens: list[str], position: int) -> tuple[Unit, int]:
    if position >= len(tokens):
        raise UnitError("unexpected end of unit string")
    token = tokens[position]
    if token == "(":
        value, position = _parse_expression(tokens, position + 1)
        if position >= len(tokens) or tokens[position] != ")":
            raise UnitError("missing closing parenthesis in unit string")
        position += 1
    elif token in _NAMED:
        value = _NAMED[token]
        position += 1
    elif token == "1":
        value = DIMENSIONLESS
        position += 1
    else:
        raise UnitError(f"unknown unit name {token!r}")
    if position < len(tokens) and tokens[position] == "^":
        position += 1
        sign = 1.0
        if position < len(tokens) and tokens[position] == "-":
            sign = -1.0
            position += 1
        if position >= len(tokens):
            raise UnitError("missing exponent in unit string")
        try:
            exponent = sign * float(tokens[position])
        except ValueError as exc:
            raise UnitError(f"invalid exponent {tokens[position]!r}") from exc
        value = value ** exponent
        position += 1
    return value, position


def infer_unit(expr: Expr, environment: Mapping[str, Unit]) -> Unit:
    """Infer the dimension of an expression, raising on inconsistency."""
    if isinstance(expr, Const):
        return DIMENSIONLESS
    if isinstance(expr, (Var, Param)):
        if expr.name not in environment:
            raise UnitError(f"no unit declared for {expr.name!r}")
        return environment[expr.name]
    if isinstance(expr, Unary):
        argument = infer_unit(expr.arg, environment)
        if expr.op in {"neg", "abs"}:
            return argument
        if expr.op == "sqrt":
            return argument ** 0.5
        if expr.op in {"sin", "cos", "exp", "log", "tanh"}:
            if not argument.is_dimensionless():
                raise UnitError(f"{expr.op} requires a dimensionless argument, got {argument}")
            return DIMENSIONLESS
        raise UnitError(f"unknown unary op {expr.op!r}")
    if isinstance(expr, Binary):
        left = infer_unit(expr.left, environment)
        right = infer_unit(expr.right, environment)
        if expr.op in {"add", "sub"}:
            if left != right:
                raise UnitError(f"{expr.op} requires equal dimensions: {left} vs {right}")
            return left
        if expr.op == "mul":
            return left * right
        if expr.op == "div":
            return left / right
        if expr.op == "pow":
            if not isinstance(expr.right, Const):
                raise UnitError("unit inference requires a numeric constant exponent")
            return left ** float(expr.right.value)
        raise UnitError(f"unknown binary op {expr.op!r}")
    raise UnitError(f"cannot infer unit for {type(expr).__name__}")


def assert_unit(expr: Expr, environment: Mapping[str, Unit], expected: Unit) -> None:
    """Raise :class:`UnitError` unless ``expr`` has the expected dimension."""
    actual = infer_unit(expr, environment)
    if actual != expected:
        raise UnitError(f"expected {expected}, got {actual}")


def law_unit_consistent(law: object, input_units: Mapping[str, Unit],
                        param_units: Mapping[str, Unit],
                        output_units: Mapping[str, Unit]) -> bool:
    """Check every output of a law against declared units."""
    from ..core.mechanism import Law

    if not isinstance(law, Law):
        raise TypeError("law_unit_consistent expects a Law")
    environment = {**input_units, **param_units}
    for output in law.outputs:
        if output not in output_units:
            raise UnitError(f"no unit declared for output {output!r}")
        actual = infer_unit(law.expressions[output], environment)
        if actual != output_units[output]:
            return False
    return True
