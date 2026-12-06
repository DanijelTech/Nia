"""A small, fully serialisable symbolic expression language.

NIA's knowledge unit is a *mechanism*, and a mechanism's laws must survive a
round-trip through persistent memory and remain executable.  Plain Python
callables cannot do that, so laws are expressed as trees of :class:`Expr`
nodes.  The same trees are produced by symbolic regression and consumed by
mechanism evaluation, which keeps discovery and representation on one code
path instead of two.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np


class Expr(ABC):
    """Base class for expression nodes."""

    @abstractmethod
    def evaluate(self, env: Mapping[str, float | np.ndarray]) -> float | np.ndarray:
        """Evaluate under ``env`` (variable/parameter name -> scalar or array)."""

    @abstractmethod
    def children(self) -> list["Expr"]:
        """Direct child expressions."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation."""

    def variables(self) -> set[str]:
        out: set[str] = set()
        for c in self.children():
            out |= c.variables()
        return out

    def parameters(self) -> set[str]:
        out: set[str] = set()
        for c in self.children():
            out |= c.parameters()
        return out

    def complexity(self) -> int:
        return 1 + sum(c.complexity() for c in self.children())

    def __str__(self) -> str:  # pragma: no cover - convenience only
        return _render(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Expr":
        return _from_dict(d)


@dataclass(frozen=True)
class Const(Expr):
    value: float

    def evaluate(self, env: Mapping[str, float | np.ndarray]) -> float:
        return float(self.value)

    def children(self) -> list[Expr]:
        return []

    def to_dict(self) -> dict[str, Any]:
        return {"op": "const", "value": self.value}


@dataclass(frozen=True)
class Var(Expr):
    name: str

    def evaluate(self, env: Mapping[str, float | np.ndarray]) -> float | np.ndarray:
        if self.name not in env:
            raise KeyError(f"variable {self.name!r} not bound")
        return env[self.name]

    def variables(self) -> set[str]:
        return {self.name}

    def children(self) -> list[Expr]:
        return []

    def to_dict(self) -> dict[str, Any]:
        return {"op": "var", "name": self.name}


@dataclass(frozen=True)
class Param(Expr):
    name: str

    def evaluate(self, env: Mapping[str, float | np.ndarray]) -> float | np.ndarray:
        if self.name not in env:
            raise KeyError(f"parameter {self.name!r} not bound")
        return env[self.name]

    def parameters(self) -> set[str]:
        return {self.name}

    def children(self) -> list[Expr]:
        return []

    def to_dict(self) -> dict[str, Any]:
        return {"op": "param", "name": self.name}


_BINARY = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
    "pow": np.power,
}

_UNARY = {
    "neg": np.negative,
    "sin": np.sin,
    "cos": np.cos,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "tanh": np.tanh,
}


@dataclass(frozen=True)
class Binary(Expr):
    op: str
    left: Expr
    right: Expr

    def __post_init__(self) -> None:
        if self.op not in _BINARY:
            raise ValueError(f"unknown binary op {self.op!r}")

    def evaluate(self, env: Mapping[str, float | np.ndarray]) -> float | np.ndarray:
        with np.errstate(all="ignore"):
            return _BINARY[self.op](self.left.evaluate(env), self.right.evaluate(env))

    def children(self) -> list[Expr]:
        return [self.left, self.right]

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.op, "left": self.left.to_dict(), "right": self.right.to_dict()}


@dataclass(frozen=True)
class Unary(Expr):
    op: str
    arg: Expr

    def __post_init__(self) -> None:
        if self.op not in _UNARY:
            raise ValueError(f"unknown unary op {self.op!r}")

    def evaluate(self, env: Mapping[str, float | np.ndarray]) -> float | np.ndarray:
        with np.errstate(all="ignore"):
            return _UNARY[self.op](self.arg.evaluate(env))

    def children(self) -> list[Expr]:
        return [self.arg]

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.op, "arg": self.arg.to_dict()}


def _from_dict(d: dict[str, Any]) -> Expr:
    op = d["op"]
    if op == "const":
        return Const(float(d["value"]))
    if op == "var":
        return Var(str(d["name"]))
    if op == "param":
        return Param(str(d["name"]))
    if op in _BINARY:
        return Binary(op, _from_dict(d["left"]), _from_dict(d["right"]))
    if op in _UNARY:
        return Unary(op, _from_dict(d["arg"]))
    raise ValueError(f"unknown expression op {op!r}")


def _render(e: Expr) -> str:
    if isinstance(e, Const):
        return f"{e.value:g}"
    if isinstance(e, Var):
        return e.name
    if isinstance(e, Param):
        return e.name
    if isinstance(e, Unary):
        return f"{e.op}({_render(e.arg)})"
    if isinstance(e, Binary):
        return f"({_render(e.left)} {e.op} {_render(e.right)})"
    return "<?>"


def substitute(expr: Expr, mapping: Mapping[str, Expr]) -> Expr:
    """Return ``expr`` with variables replaced by expressions in ``mapping``."""
    if isinstance(expr, Var):
        return mapping.get(expr.name, expr)
    if isinstance(expr, (Const, Param)):
        return expr
    if isinstance(expr, Unary):
        return Unary(expr.op, substitute(expr.arg, mapping))
    if isinstance(expr, Binary):
        return Binary(expr.op, substitute(expr.left, mapping),
                      substitute(expr.right, mapping))
    raise TypeError(f"cannot substitute in {type(expr).__name__}")


def bind_parameters(expr: Expr, params: Mapping[str, float]) -> Expr:
    """Replace every :class:`Param` with a :class:`Const` fitted value.

    A missing parameter raises instead of leaving a symbol that cannot be
    evaluated.  The result is still a serialisable expression tree.
    """
    if isinstance(expr, Param):
        if expr.name not in params:
            raise KeyError(f"missing fitted parameter {expr.name!r}")
        return Const(float(params[expr.name]))
    if isinstance(expr, (Const, Var)):
        return expr
    if isinstance(expr, Unary):
        return Unary(expr.op, bind_parameters(expr.arg, params))
    if isinstance(expr, Binary):
        return Binary(expr.op, bind_parameters(expr.left, params),
                      bind_parameters(expr.right, params))
    raise TypeError(f"cannot bind parameters in {type(expr).__name__}")


def evaluate_arrays(
    expr: Expr, variables: Mapping[str, np.ndarray],
    params: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Evaluate ``expr`` over arrays; returns a float array broadcast to input length."""
    env: dict[str, float | np.ndarray] = dict(variables)
    if params:
        env.update(params)
    lengths = {np.asarray(v).size for v in variables.values()}
    if len(lengths) > 1:
        raise ValueError("all variable arrays must have equal length")
    out = np.asarray(expr.evaluate(env), dtype=float)
    if out.ndim == 0:
        n = next(iter(lengths)) if lengths else 1
        out = np.full(n, float(out))
    return out
