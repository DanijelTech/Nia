"""Symbolic regression over a bounded expression grammar.

NIA must produce *mechanisms*, not opaque predictors.  This routine searches
a grammar of interpretable structures, fits a single multiplicative constant
in closed form, and selects by BIC (an MDL criterion).  It returns a
serialisable :class:`~nia.expression.Expr` that can be embedded directly in a
law, together with the parameter's uncertainty.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..expression import Binary, Const, Expr, Param, Unary, Var
from ..uncertainty import Gaussian

_BINARY_OPS = ("add", "sub", "mul", "div", "pow")
_UNARY_OPS = ("sin", "cos", "exp", "log", "sqrt")


def _choose_param_name(names: list[str]) -> str:
    """Return a parameter name that cannot collide with an input variable.

    ``a`` is used when available; otherwise underscores are appended until the
    name is free.  This keeps the symbolic model executable even when a domain
    contains a variable literally named ``a`` (which would otherwise be
    shadowed by the fitted constant and produce silently wrong predictions).
    """
    candidate = "a"
    while candidate in names:
        candidate += "_"
    return candidate


@dataclass
class SymbolicModel:
    expr: Expr
    param_value: float
    param_variance: float
    rss: float
    bic: float
    r2: float
    n: int
    param_name: str = "a"

    def predict(self, variables: dict[str, np.ndarray]) -> np.ndarray:
        env: dict[str, float | np.ndarray] = {k: v for k, v in variables.items()}
        env[self.param_name] = self.param_value
        return np.asarray(self.expr.evaluate(env), dtype=float)

    def parameter_distribution(self, name: str | None = None) -> Gaussian:
        if name is not None and name != self.param_name:
            raise ValueError(
                f"parameter is named {self.param_name!r}, not {name!r}")
        return Gaussian([self.param_value], [[max(self.param_variance, 1e-12)]])

    def predictive_std(self, variables: dict[str, np.ndarray]) -> np.ndarray:
        """Predictive std combining residual noise and parameter uncertainty."""
        sigma2 = self.rss / max(self.n - 1, 1)
        h = max(abs(self.param_value) * 1e-6, 1e-9)
        env: dict[str, float | np.ndarray] = {k: v for k, v in variables.items()}
        env[self.param_name] = self.param_value + h
        up = np.asarray(self.expr.evaluate(env), dtype=float)
        env[self.param_name] = self.param_value - h
        down = np.asarray(self.expr.evaluate(env), dtype=float)
        grad = (up - down) / (2 * h)
        return np.asarray(
            np.sqrt(np.clip(sigma2 + grad ** 2 * self.param_variance, 1e-18, None)),
            dtype=float,
        )


def _flatten_product(expr: Expr) -> list[Expr]:
    if isinstance(expr, Binary) and expr.op == "mul":
        return _flatten_product(expr.left) + _flatten_product(expr.right)
    return [expr]


def _is_mass_action_factor(expr: Expr) -> bool:
    if isinstance(expr, Var):
        return True
    return (isinstance(expr, Binary) and expr.op == "pow"
            and isinstance(expr.left, Var)
            and isinstance(expr.right, Const))


def classify_form(expr: Expr) -> str:
    """Classify a fitted expression into a structural signature.

    The signature is what allows cross-domain analogy: two laws that are both
    a constant times a ratio share ``ratio_law`` regardless of their domain.
    A constant times a product of powers is the mass-action signature of
    chemical kinetics; it is distinguished from a plain product so the shared
    structure search does not confuse ``k*A^2*B`` with ``k*A*B``.
    """
    factors = _flatten_product(expr)
    if (len(factors) >= 3 and isinstance(factors[0], Param)
            and all(_is_mass_action_factor(factor)
                    for factor in factors[1:])
            and any(isinstance(factor, Binary) and factor.op == "pow"
                    for factor in factors[1:])):
        return "mass_action"
    node = expr
    if isinstance(node, Binary) and node.op == "mul":
        left, right = node.left, node.right
        if isinstance(left, Param) and not isinstance(right, Param):
            node = right
        elif isinstance(right, Param) and not isinstance(left, Param):
            node = left
    if isinstance(node, Binary):
        if node.op == "div":
            return "ratio_law"
        if node.op == "mul":
            return "product_law"
        if node.op == "pow":
            return "power_law"
    if isinstance(node, Unary):
        if node.op == "sqrt":
            return "sqrt_law"
        if node.op in ("sin", "cos"):
            return "periodic_law"
        if node.op in ("exp", "log"):
            return "exponential_law"
    return "symbolic"


def _enumerate_structures(names: list[str], max_nodes: int, cap: int) -> list[Expr]:
    leaves: list[Expr] = [Var(n) for n in names] + [Const(1.0), Const(2.0)]
    levels: dict[int, list[Expr]] = {1: leaves}
    all_structs: list[Expr] = list(leaves)
    for size in range(2, max_nodes + 1):
        current: list[Expr] = []
        for child in levels.get(size - 1, []):
            for op in _UNARY_OPS:
                current.append(Unary(op, child))
        for i in range(1, size - 1):
            j = size - 1 - i
            for left in levels.get(i, []):
                for right in levels.get(j, []):
                    for op in _BINARY_OPS:
                        current.append(Binary(op, left, right))
        seen: set[str] = set()
        unique: list[Expr] = []
        for e in current:
            s = str(e)
            if s not in seen:
                seen.add(s)
                unique.append(e)
        unique = unique[:cap]
        levels[size] = unique
        all_structs.extend(unique)
        if len(all_structs) > 4 * cap:
            break
    return all_structs


def _safe_eval(expr: Expr, variables: dict[str, np.ndarray]) -> np.ndarray | None:
    with np.errstate(all="ignore"):
        try:
            g = np.asarray(expr.evaluate(variables), dtype=float)
        except (FloatingPointError, OverflowError, ValueError, ZeroDivisionError):
            return None
    if g.ndim == 0:
        g = np.full(next(iter(variables.values())).size, float(g))
    if not np.all(np.isfinite(g)) or np.max(np.abs(g)) > 1e8:
        return None
    return g


def symbolic_regression_candidates(
    variables: dict[str, np.ndarray],
    target: np.ndarray,
    max_nodes: int = 4,
    cap: int = 1500,
    complexity_penalty: float = 1.0,
) -> list[SymbolicModel]:
    """Rank interpretable models ``y ~ a * g(x)`` by BIC (best first)."""
    names = list(variables)
    if not names:
        raise ValueError("symbolic regression needs at least one variable")
    param_name = _choose_param_name(names)
    y = np.asarray(target, dtype=float)
    n = y.size
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    results: list[SymbolicModel] = []
    for structure in _enumerate_structures(names, max_nodes, cap):
        g = _safe_eval(structure, variables)
        if g is None:
            continue
        gg = float(g @ g)
        if gg < 1e-12:
            continue
        a = float(g @ y) / gg
        candidates = [(structure, 1.0, structure.complexity()),
                      (Binary("mul", Param(param_name), structure), a,
                       structure.complexity() + 2)]
        for expr, param, k in candidates:
            pred = param * g
            rss = float(np.sum((y - pred) ** 2))
            rss = max(rss, 1e-18)
            bic = n * np.log(rss / n) + complexity_penalty * k * np.log(n)
            r2 = 1.0 - rss / ss_tot if ss_tot > 0 else 0.0
            sigma2 = rss / max(n - 1, 1)
            results.append(SymbolicModel(expr=expr, param_value=param,
                                         param_variance=sigma2 / gg, rss=rss, bic=float(bic),
                                         r2=float(r2), n=n, param_name=param_name))
    results.sort(key=lambda m: m.bic)
    return results


def symbolic_regression(
    variables: dict[str, np.ndarray],
    target: np.ndarray,
    max_nodes: int = 4,
    cap: int = 1500,
    complexity_penalty: float = 1.0,
) -> SymbolicModel:
    """Return the single best BIC model, or raise if the grammar found none."""
    ranked = symbolic_regression_candidates(variables, target, max_nodes, cap, complexity_penalty)
    if not ranked:
        raise ValueError("no admissible expression found in the grammar")
    return ranked[0]


def refit_symbolic_model(
    model: SymbolicModel, variables: dict[str, np.ndarray], target: np.ndarray
) -> SymbolicModel:
    """Refit a fixed expression's constant on new data (structure held fixed)."""
    y = np.asarray(target, dtype=float)
    n = y.size
    env: dict[str, float | np.ndarray] = {k: v for k, v in variables.items()}
    has_param = model.param_name in model.expr.parameters()
    env[model.param_name] = 1.0
    g = np.asarray(model.expr.evaluate(env), dtype=float)
    if g.ndim == 0:
        g = np.full(n, float(g))
    if not np.all(np.isfinite(g)):
        raise ValueError("expression is not finite on the refit data")
    gg = float(g @ g)
    if gg < 1e-12:
        raise ValueError("expression is degenerate on the refit data")
    a = float(g @ y) / gg if has_param else 1.0
    pred = a * g
    rss = max(float(np.sum((y - pred) ** 2)), 1e-18)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    k = model.expr.complexity() + (1 if has_param else 0)
    bic = n * np.log(rss / n) + k * np.log(n)
    sigma2 = rss / max(n - 1, 1)
    return SymbolicModel(expr=model.expr, param_value=a,
                         param_variance=(sigma2 / gg if has_param else 0.0),
                         rss=rss, bic=float(bic),
                         r2=(1.0 - rss / ss_tot if ss_tot > 0 else 0.0), n=n,
                         param_name=model.param_name)
