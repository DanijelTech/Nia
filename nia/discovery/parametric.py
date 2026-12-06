"""Multi-parameter symbolic regression over an interpretable template library.

The original symbolic regression fits a single multiplicative constant.  This
module adds bounded nonlinear least-squares fitting for templates with two or
three parameters (power laws, products of powers, exponentials, sinusoids,
affine/quadratic forms and ratios).  Every model carries a BIC score, a full
parameter covariance and a predictive standard deviation.  A permutation test
provides a false-discovery guard for the selected structure.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from ..core.mechanism import Law
from ..expression import Binary, Const, Expr, Param, Unary, Var
from ..numerics import decompose_predictive_variance, nearest_psd
from ..uncertainty import Distribution, Gaussian


@dataclass(frozen=True)
class Template:
    expr: Expr
    initial: dict[str, float]
    bounds: tuple[list[float], list[float]] | None = None


@dataclass
class ParametricModel:
    expr: Expr
    param_names: list[str]
    params: dict[str, float]
    param_covariance: np.ndarray
    rss: float
    bic: float
    r2: float
    n: int

    def _env(self, variables: dict[str, np.ndarray]) -> dict[str, Any]:
        env: dict[str, Any] = {name: np.asarray(values, dtype=float)
                               for name, values in variables.items()}
        parameter_values: dict[str, Any] = {
            name: float(value) for name, value in self.params.items()}
        env.update(parameter_values)
        return env

    def predict(self, variables: dict[str, np.ndarray]) -> np.ndarray:
        predicted = np.asarray(self.expr.evaluate(self._env(variables)), dtype=float)
        if predicted.ndim == 0:
            n = next(iter(variables.values())).size if variables else 1
            predicted = np.full(n, float(predicted))
        return predicted

    def _parameter_gradient(self, variables: dict[str, np.ndarray]) -> np.ndarray:
        """Central-difference derivative of the prediction per parameter."""
        n = next(iter(variables.values())).size if variables else 1
        gradient = np.zeros((n, len(self.param_names)))
        for j, name in enumerate(self.param_names):
            step = max(abs(self.params[name]) * 1e-6, 1e-9)
            up = dict(self.params)
            down = dict(self.params)
            up[name] += step
            down[name] -= step
            env_up: dict[str, Any] = {key: np.asarray(value, dtype=float)
                                      for key, value in variables.items()}
            up_values: dict[str, Any] = {key: float(value) for key, value in up.items()}
            env_up.update(up_values)
            env_down: dict[str, Any] = {key: np.asarray(value, dtype=float)
                                        for key, value in variables.items()}
            down_values: dict[str, Any] = {
                key: float(value) for key, value in down.items()}
            env_down.update(down_values)
            grad = (np.asarray(self.expr.evaluate(env_up), dtype=float)
                    - np.asarray(self.expr.evaluate(env_down), dtype=float)) / (2 * step)
            gradient[:, j] = np.broadcast_to(grad, (n,))
        return gradient

    def predictive_components(self, variables: dict[str, np.ndarray]
                              ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(aleatoric, epistemic)`` predictive variances per row."""
        dof = max(self.n - len(self.param_names), 1)
        noise = self.rss / dof
        gradient = self._parameter_gradient(variables)
        return decompose_predictive_variance(
            noise, gradient, self.param_covariance)

    def predictive_std(self, variables: dict[str, np.ndarray]) -> np.ndarray:
        aleatoric, epistemic = self.predictive_components(variables)
        variance = np.clip(aleatoric + epistemic, 1e-18, None)
        return np.asarray(np.sqrt(variance), dtype=float)

    def parameter_distributions(self) -> dict[str, Gaussian]:
        return {
            name: Gaussian([self.params[name]],
                           [[max(float(self.param_covariance[i, i]), 1e-12)]])
            for i, name in enumerate(self.param_names)
        }

    def to_law(self, name: str, inputs: list[str], output: str,
               form: str = "parametric") -> Law:
        params: dict[str, Distribution] = dict(self.parameter_distributions())
        return Law(name, list(inputs), [output], {output: self.expr},
                   params, form=form, description=str(self.expr))


def _param(name: str) -> Param:
    return Param(name)


def _power(x: str) -> Template:
    return Template(Binary("mul", _param("p0"), Binary("pow", Var(x), _param("p1"))),
                    {"p0": 1.0, "p1": 1.0})


def _product_power(x: str, y: str) -> Template:
    expr = Binary("mul", _param("p0"),
                  Binary("mul", Binary("pow", Var(x), _param("p1")),
                         Binary("pow", Var(y), _param("p2"))))
    return Template(expr, {"p0": 1.0, "p1": 1.0, "p2": 1.0})


def _power_ratio(x: str, y: str) -> Template:
    expr = Binary("mul", _param("p0"),
                  Binary("div", Binary("pow", Var(x), _param("p1")),
                         Binary("pow", Var(y), _param("p2"))))
    return Template(expr, {"p0": 1.0, "p1": 1.0, "p2": 1.0})


def _exponential(x: str, decay: bool) -> Template:
    exponent: Expr = Binary("mul", _param("p1"), Var(x))
    if decay:
        exponent = Unary("neg", exponent)
    return Template(Binary("mul", _param("p0"), Unary("exp", exponent)),
                    {"p0": 1.0, "p1": 1.0},
                    ([0.0, 0.0], [np.inf, np.inf]) if decay else None)


def _sinusoid(x: str) -> Template:
    phase = Binary("add", Binary("mul", _param("p1"), Var(x)), _param("p2"))
    return Template(Binary("mul", _param("p0"), Unary("sin", phase)),
                    {"p0": 1.0, "p1": 1.0, "p2": 0.0},
                    ([0.0, -np.inf, -np.inf], [np.inf, np.inf, np.inf]))


def _affine(x: str) -> Template:
    return Template(Binary("add", Binary("mul", _param("p0"), Var(x)), _param("p1")),
                    {"p0": 1.0, "p1": 0.0})


def _quadratic(x: str) -> Template:
    expr = Binary("add",
                  Binary("add", Binary("mul", _param("p0"),
                                       Binary("pow", Var(x), Const(2.0))),
                         Binary("mul", _param("p1"), Var(x))),
                  _param("p2"))
    return Template(expr, {"p0": 1.0, "p1": 1.0, "p2": 0.0})


def _ratio(x: str, y: str) -> Template:
    return Template(Binary("mul", _param("p0"), Binary("div", Var(x), Var(y))),
                    {"p0": 1.0})


def _product(x: str, y: str) -> Template:
    return Template(Binary("mul", _param("p0"), Binary("mul", Var(x), Var(y))),
                    {"p0": 1.0})


def templates(variable_names: list[str], max_params: int = 3,
              include_trig: bool = True) -> list[Template]:
    """Return the bounded, interpretable template library."""
    out: list[Template] = []
    for name in variable_names:
        out.append(_power(name))
        out.append(_exponential(name, decay=True))
        out.append(_exponential(name, decay=False))
        out.append(_affine(name))
        if max_params >= 3:
            out.append(_quadratic(name))
            if include_trig:
                out.append(_sinusoid(name))
    for x, y in combinations(variable_names, 2):
        out.append(_ratio(x, y))
        out.append(_ratio(y, x))
        out.append(_product(x, y))
        if max_params >= 3:
            out.append(_product_power(x, y))
            out.append(_product_power(y, x))
            out.append(_power_ratio(x, y))
            out.append(_power_ratio(y, x))
    seen: set[str] = set()
    unique: list[Template] = []
    for template in out:
        key = str(template.expr)
        if key not in seen:
            seen.add(key)
            unique.append(template)
    return unique


def _integer_power(name: str, order: int) -> Expr | None:
    if order == 0:
        return None
    if order == 1:
        return Var(name)
    return Binary("pow", Var(name), Const(float(order)))


def _mass_action_expression(names: list[str],
                            orders: tuple[int, ...]) -> Expr:
    expression: Expr = Param("p0")
    for name, order in zip(names, orders):
        factor = _integer_power(name, order)
        if factor is not None:
            expression = Binary("mul", expression, factor)
    return expression


def fit_mass_action(variables: dict[str, np.ndarray], target: np.ndarray,
                    max_order: int = 3,
                    max_variables: int = 4) -> ParametricModel:
    """Fit ``rate = k * product(concentration_i ** order_i)``.

    Orders are non-negative integers, which is the mass-action grammar of
    chemical kinetics.  The rate constant is linear in the monomial, so each
    order tuple is solved in closed form and the whole bounded grammar is
    ranked by BIC.  Non-integer orders belong to the power-law templates and
    are deliberately not mixed into this model class.
    """
    names = list(variables)
    if not names:
        raise ValueError("mass-action fit needs at least one variable")
    if len(names) > max_variables:
        raise ValueError(
            f"mass-action grammar is bounded to {max_variables} reactants")
    if max_order < 1:
        raise ValueError("max_order must be at least 1")
    y = np.asarray(target, dtype=float)
    if y.ndim != 1 or y.size < 2:
        raise ValueError(
            "target must be a one-dimensional array with at least two values")
    columns = [np.asarray(variables[name], dtype=float) for name in names]
    if any(column.size != y.size for column in columns):
        raise ValueError("all variables and the target must have the same length")
    combinations = (max_order + 1) ** len(names) - 1
    if combinations > 20000:
        raise ValueError(
            "mass-action order grid is too large; reduce max_order or variables")
    best: ParametricModel | None = None
    for orders in np.ndindex(*(max_order + 1,) * len(names)):
        if all(order == 0 for order in orders):
            continue
        feature = np.ones(y.size)
        for column, order in zip(columns, orders):
            if order:
                feature = feature * column ** order
        norm = float(feature @ feature)
        if not np.isfinite(norm) or norm <= 1e-18:
            continue
        rate = float(feature @ y) / norm
        if not np.isfinite(rate):
            continue
        predicted = rate * feature
        residual = y - predicted
        rss = float(residual @ residual)
        if not np.isfinite(rss):
            continue
        n = y.size
        dof = max(n - 1, 1)
        sigma2 = rss / dof
        covariance = np.array([[max(sigma2 / norm, 1e-18)]])
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - rss / ss_tot if ss_tot > 0.0 else 0.0
        active = sum(1 for order in orders if order)
        bic = float(n * np.log(max(rss, 1e-18) / n)
                    + (active + 1) * np.log(n))
        candidate = ParametricModel(
            _mass_action_expression(names, tuple(int(o) for o in orders)),
            ["p0"], {"p0": rate}, covariance, rss, bic, float(r2), n)
        if best is None or candidate.bic < best.bic:
            best = candidate
    if best is None:
        raise ValueError("no mass-action monomial could be fitted")
    return best


def _log_linear_initial(x: np.ndarray, y: np.ndarray,
                        slope_sign: float = 1.0) -> tuple[float, float] | None:
    if np.any(x <= 0.0) or np.any(y <= 0.0):
        return None
    design = np.column_stack([np.ones(x.size), slope_sign * x])
    coefficient, *_ = np.linalg.lstsq(design, np.log(y), rcond=None)
    return float(np.exp(coefficient[0])), float(coefficient[1])


def _initial_guess(template: Template, variables: dict[str, np.ndarray],
                   target: np.ndarray) -> dict[str, float]:
    y = np.asarray(target, dtype=float)
    initial = dict(template.initial)
    text = str(template.expr)
    used = sorted(template.expr.variables())

    if "sin" in text and used:
        x = np.asarray(variables[used[0]], dtype=float)
        span = float(np.max(x) - np.min(x)) if x.size else 1.0
        initial["p0"] = float(np.std(y) + 1e-9)
        initial["p1"] = float(2.0 * np.pi / (abs(span) + 1e-9))
        initial["p2"] = 0.0
        return initial

    if "exp" in text and used:
        x = np.asarray(variables[used[0]], dtype=float)
        sign = -1.0 if "neg" in text else 1.0
        fit = _log_linear_initial(x, y, sign)
        if fit is not None:
            initial["p0"], initial["p1"] = fit
            return initial
        initial["p0"] = float(np.max(np.abs(y)) + 1e-9)
        initial["p1"] = float(1.0 / (np.std(x) + 1e-12))
        return initial

    if "pow" in text and "p1" in initial and "p2" in initial and len(used) == 2:
        if np.all(y > 0.0) and all(np.all(variables[name] > 0.0) for name in used):
            denominator = -1.0 if "div" in text else 1.0
            design = np.column_stack([
                np.ones(y.size),
                np.log(variables[used[0]]),
                denominator * np.log(variables[used[1]]),
            ])
            coefficient, *_ = np.linalg.lstsq(design, np.log(y), rcond=None)
            initial["p0"] = float(np.exp(coefficient[0]))
            initial["p1"] = float(coefficient[1])
            initial["p2"] = float(coefficient[2])
            return initial

    if "pow" in text and "p1" in initial and "p2" not in initial and used:
        x = np.asarray(variables[used[0]], dtype=float)
        fit = _log_linear_initial(x, y, 1.0)
        if fit is not None:
            initial["p0"] = fit[0]
            # log-linear fit gives p0 * exp(p1 * x); for a power law use the
            # slope of log(y) against log(x) instead.
            if np.all(x > 0.0) and np.all(y > 0.0):
                slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
                initial["p0"] = float(np.exp(intercept))
                initial["p1"] = float(slope)
            return initial

    if "pow" in text and "p2" in initial and used:
        x = np.asarray(variables[used[0]], dtype=float)
        design = np.column_stack([x ** 2, x, np.ones(x.size)])
        coefficient, *_ = np.linalg.lstsq(design, y, rcond=None)
        initial["p0"], initial["p1"], initial["p2"] = map(float, coefficient)
        return initial

    if "pow" not in text and "p2" not in initial and "p1" in initial and used:
        x = np.asarray(variables[used[0]], dtype=float)
        design = np.column_stack([x, np.ones(x.size)])
        coefficient, *_ = np.linalg.lstsq(design, y, rcond=None)
        initial["p0"], initial["p1"] = map(float, coefficient)
        return initial

    if "p0" in initial and len(initial) == 1:
        env: dict[str, Any] = {name: np.asarray(values, dtype=float)
                               for name, values in variables.items()}
        unit_params: dict[str, Any] = {
            name: 1.0 for name in template.expr.parameters()}
        env.update(unit_params)
        feature = np.asarray(template.expr.evaluate(env), dtype=float)
        if feature.ndim == 0:
            feature = np.full(y.size, float(feature))
        norm = float(feature @ feature)
        if norm > 1e-15:
            initial["p0"] = float(feature @ y / norm)
    return initial


def fit_parametric_model(template: Template, variables: dict[str, np.ndarray],
                         target: np.ndarray, max_nfev: int = 2000) -> ParametricModel:
    """Fit one template with bounded nonlinear least squares."""
    y = np.asarray(target, dtype=float)
    if y.ndim != 1 or y.size < 2:
        raise ValueError("target must be a one-dimensional array with at least two values")
    lengths = {np.asarray(values).size for values in variables.values()}
    if lengths != {y.size}:
        raise ValueError("all variables and the target must have the same length")
    param_names = sorted(template.expr.parameters())
    initial = _initial_guess(template, variables, y)
    x0 = np.array([initial[name] for name in param_names], dtype=float)
    base_env = {name: np.asarray(values, dtype=float)
                for name, values in variables.items()}
    bounds = template.bounds
    if bounds is not None:
        lower = np.asarray(bounds[0], dtype=float)
        upper = np.asarray(bounds[1], dtype=float)
        x0 = np.clip(x0, lower + 1e-12, upper - 1e-12)

    def residuals(theta: np.ndarray) -> np.ndarray:
        env: dict[str, Any] = dict(base_env)
        env.update({name: float(theta[i]) for i, name in enumerate(param_names)})
        predicted = np.asarray(template.expr.evaluate(env), dtype=float)
        if predicted.ndim == 0:
            predicted = np.full(y.size, float(predicted))
        return np.asarray(predicted - y, dtype=float)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result = least_squares(
            residuals, x0,
            bounds=(bounds[0], bounds[1]) if bounds is not None else (-np.inf, np.inf),
            method="trf", max_nfev=max_nfev)
    residual = np.asarray(result.fun, dtype=float)
    if (not result.success or not np.all(np.isfinite(result.x))
            or not np.all(np.isfinite(residual))):
        raise ValueError("nonlinear fit did not converge to finite parameters")
    rss = float(residual @ residual)
    if not np.isfinite(rss):
        raise ValueError("nonlinear fit produced a non-finite residual")
    n = y.size
    dof = max(n - len(param_names), 1)
    sigma2 = rss / dof
    jac = np.asarray(result.jac, dtype=float)
    covariance = nearest_psd(sigma2 * np.linalg.pinv(jac.T @ jac))
    params = {name: float(result.x[i]) for i, name in enumerate(param_names)}
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - rss / ss_tot if ss_tot > 0.0 else 0.0
    bic = n * np.log(max(rss, 1e-18) / n) + (template.expr.complexity()
                                               + len(param_names)) * np.log(n)
    return ParametricModel(template.expr, param_names, params, covariance,
                           rss, float(bic), float(r2), n)


def parametric_regression(variables: dict[str, np.ndarray], target: np.ndarray,
                          max_params: int = 3, include_trig: bool = True
                          ) -> list[ParametricModel]:
    """Fit the template library and return models ordered by BIC (best first)."""
    if not variables:
        raise ValueError("parametric regression needs at least one variable")
    candidates: list[ParametricModel] = []
    for template in templates(list(variables), max_params, include_trig):
        try:
            model = fit_parametric_model(template, variables, target)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if not np.all(np.isfinite(model.predict(variables))):
            continue
        candidates.append(model)
    # A one-reactant mass-action law is a power law with an integer exponent,
    # already covered by the template library; adding it twice would only
    # rename the parameters without adding a new structure.
    if len(variables) >= 2:
        try:
            mass_action = fit_mass_action(
                variables, target, max_order=max(1, min(max_params, 3)))
        except (ValueError, np.linalg.LinAlgError):
            pass
        else:
            if np.all(np.isfinite(mass_action.predict(variables))):
                candidates.append(mass_action)
    candidates.sort(key=lambda model: model.bic)
    return candidates


def select_parametric(variables: dict[str, np.ndarray], target: np.ndarray,
                      max_params: int = 3, include_trig: bool = True
                      ) -> ParametricModel:
    ranked = parametric_regression(variables, target, max_params, include_trig)
    if not ranked:
        raise ValueError("no parametric template could be fitted")
    return ranked[0]


def constant_bic(target: np.ndarray) -> float:
    y = np.asarray(target, dtype=float)
    rss = float(np.sum((y - y.mean()) ** 2))
    return float(y.size * np.log(max(rss / max(y.size, 1), 1e-18)) + np.log(y.size))


def permutation_pvalue(model: ParametricModel, variables: dict[str, np.ndarray],
                       target: np.ndarray, n_perm: int = 200,
                       rng: np.random.Generator | None = None) -> float:
    """Permutation p-value for the fitted structure (smaller is stronger)."""
    if n_perm < 1:
        raise ValueError("n_perm must be positive")
    rng = rng or np.random.default_rng(0)
    y = np.asarray(target, dtype=float)
    template = Template(model.expr, dict(model.params))
    better = 0
    for _ in range(n_perm):
        permuted = rng.permutation(y)
        try:
            fitted = fit_parametric_model(template, variables, permuted)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if fitted.rss <= model.rss:
            better += 1
    return float((better + 1) / (n_perm + 1))


def false_discovery_guard(model: ParametricModel, variables: dict[str, np.ndarray],
                          target: np.ndarray, min_r2: float = 0.5,
                          n_perm: int = 200,
                          rng: np.random.Generator | None = None) -> bool:
    """Reject weak or chance-like structures."""
    if model.r2 < min_r2:
        return False
    if model.bic >= constant_bic(target):
        return False
    return permutation_pvalue(model, variables, target, n_perm, rng) <= 0.05
