"""Cross-domain unification: turn structural similarity into a transferable role schema.

Two mechanisms that share a law form, expression shape, causal motif and
dimensionless signature can be aligned into a single *shared principle*.  The
principle replaces concrete variable and parameter names with explicit roles,
so it can be instantiated in a new domain by mapping each role to that domain's
quantities and refitting only the free constants.

This is not surface analogy: construction requires multiple structural signals
and an exact recursive alignment of the expression trees.  Transfer is measured
against a constant baseline; a principle that cannot beat the baseline is
reported as not transferred.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from ..expression import Binary, Const, Expr, Param, Unary, Var
from .mechanism import Law, Mechanism
from .network import SharedStructure, _expression_shape


def _normalized_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    scale = float(np.std(y_true))
    return rmse / (scale + 1e-12)


@dataclass
class RoleBinding:
    role: str
    source: str
    target: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "source": self.source, "target": self.target}


@dataclass
class TransferResult:
    principle_id: str
    source_id: str
    target_id: str
    target_output: str
    transfer_error: float
    baseline_error: float
    train_error: float
    fitted_parameters: dict[str, float]
    parameter_sd: dict[str, float]
    n_train: int
    n_holdout: int
    tolerance: float
    transferred: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "principle_id": self.principle_id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "target_output": self.target_output,
            "transfer_error": self.transfer_error,
            "baseline_error": self.baseline_error,
            "train_error": self.train_error,
            "fitted_parameters": dict(self.fitted_parameters),
            "parameter_sd": dict(self.parameter_sd),
            "n_train": self.n_train,
            "n_holdout": self.n_holdout,
            "tolerance": self.tolerance,
            "transferred": self.transferred,
            "notes": list(self.notes),
        }


@dataclass
class SpecializationResult:
    principle_id: str
    mechanism: Mechanism | None
    transfer: TransferResult
    installed: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "principle_id": self.principle_id,
            "installed": self.installed,
            "mechanism_id": None if self.mechanism is None else self.mechanism.id,
            "mechanism": None if self.mechanism is None else self.mechanism.to_dict(),
            "transfer": self.transfer.to_dict(),
            "reason": self.reason,
        }


@dataclass
class SharedPrinciple:
    """A role-level law shared by two mechanisms."""

    id: str
    source_id: str
    target_id: str
    source_law: str
    target_law: str
    form: str
    expression_shape: str
    dimensionless_signatures: set[tuple[Any, ...]]
    output_role: str
    input_roles: list[str]
    parameter_roles: list[str]
    role_bindings: list[RoleBinding]
    canonical_expression: Expr
    source_parameter_means: dict[str, float]
    score: float
    explanation: str

    def target_name(self, role: str) -> str:
        for binding in self.role_bindings:
            if binding.role == role:
                return binding.target
        raise KeyError(f"no target binding for role {role!r}")

    def source_name(self, role: str) -> str:
        for binding in self.role_bindings:
            if binding.role == role:
                return binding.source
        raise KeyError(f"no source binding for role {role!r}")

    def transfer(self, train: dict[str, np.ndarray],
                 holdout: dict[str, np.ndarray] | None = None,
                 tolerance: float = 0.05) -> TransferResult:
        """Instantiate the principle on target data and refit free constants.

        ``train`` and ``holdout`` must contain the target names assigned by the
        role bindings and the target output.  A constant baseline is reported so
        a transfer that merely reproduces the mean is not accepted as success.
        """
        if tolerance < 0.0:
            raise ValueError("tolerance must be non-negative")
        if not train:
            raise ValueError("transfer data is empty")
        holdout = train if holdout is None else holdout
        if not holdout:
            raise ValueError("transfer holdout is empty")
        output = self.target_name(self.output_role)
        input_names = [self.target_name(role) for role in self.input_roles]
        parameter_names = [self.target_name(role) for role in self.parameter_roles]
        for label, data in (("train", train), ("holdout", holdout)):
            missing = sorted({output, *input_names} - set(data))
            if missing:
                raise KeyError(f"{label} data lacks target role names {missing}")
            lengths = {np.asarray(values).size for values in data.values()}
            if len(lengths) != 1:
                raise ValueError(f"{label} columns have inconsistent lengths")

        y_train = np.asarray(train[output], dtype=float)
        y_holdout = np.asarray(holdout[output], dtype=float)
        if not np.all(np.isfinite(y_train)) or not np.all(np.isfinite(y_holdout)):
            raise ValueError("transfer target contains non-finite values")
        target_expression = _rename_roles(
            self.canonical_expression,
            {role: self.target_name(role)
             for role in self.input_roles + self.parameter_roles},
        )

        def predict(data: dict[str, np.ndarray], theta: np.ndarray) -> np.ndarray:
            n = np.asarray(next(iter(data.values()))).size
            env: dict[str, Any] = {
                name: np.asarray(data[name], dtype=float) for name in input_names}
            env.update({name: float(theta[i]) for i, name in enumerate(parameter_names)})
            predicted = np.asarray(target_expression.evaluate(env), dtype=float)
            if predicted.ndim == 0:
                predicted = np.full(n, float(predicted))
            return predicted

        parameter_sd: dict[str, float] = {}
        if parameter_names:
            x0 = np.array([
                float(self.source_parameter_means.get(role, 1.0))
                if np.isfinite(float(self.source_parameter_means.get(role, 1.0)))
                else 1.0
                for role in self.parameter_roles
            ], dtype=float)

            def residuals(theta: np.ndarray) -> np.ndarray:
                return np.asarray(predict(train, theta) - y_train, dtype=float)

            fit = least_squares(residuals, x0, method="trf", max_nfev=2000)
            if (not fit.success or not np.all(np.isfinite(fit.x))
                    or not np.all(np.isfinite(fit.fun))):
                raise RuntimeError(
                    f"principle transfer fit did not converge: {fit.message}")
            theta = np.asarray(fit.x, dtype=float)
            residual_dof = max(y_train.size - len(parameter_names), 1)
            residual_variance = 2.0 * float(fit.cost) / residual_dof
            try:
                covariance = np.linalg.pinv(
                    np.asarray(fit.jac, dtype=float).T
                    @ np.asarray(fit.jac, dtype=float)) * residual_variance
                for index, name in enumerate(parameter_names):
                    variance = float(covariance[index, index])
                    parameter_sd[name] = float(np.sqrt(max(variance, 0.0)))
            except np.linalg.LinAlgError:
                parameter_sd = {name: 0.0 for name in parameter_names}
        else:
            theta = np.array([], dtype=float)

        train_prediction = predict(train, theta)
        holdout_prediction = predict(holdout, theta)
        train_error = _normalized_rmse(y_train, train_prediction)
        transfer_error = _normalized_rmse(y_holdout, holdout_prediction)
        baseline = np.full_like(y_holdout, float(np.mean(y_train)))
        baseline_error = _normalized_rmse(y_holdout, baseline)
        transferred = (transfer_error <= tolerance
                       and transfer_error <= baseline_error + 1e-12)
        notes: list[str] = []
        if holdout is train:
            notes.append("holdout was not provided; train error is reported")
        if transfer_error > baseline_error:
            notes.append("transfer is no better than the constant baseline")
        return TransferResult(
            principle_id=self.id,
            source_id=self.source_id,
            target_id=self.target_id,
            target_output=output,
            transfer_error=transfer_error,
            baseline_error=baseline_error,
            train_error=train_error,
            fitted_parameters={name: float(theta[i])
                               for i, name in enumerate(parameter_names)},
            parameter_sd=parameter_sd,
            n_train=int(y_train.size),
            n_holdout=int(y_holdout.size),
            tolerance=tolerance,
            transferred=bool(transferred),
            notes=notes,
        )

    def target_expression(self) -> Expr:
        """Return the canonical expression with target-domain names."""
        names = {role: self.target_name(role)
                 for role in [self.output_role, *self.input_roles,
                              *self.parameter_roles]}
        return _rename_roles(self.canonical_expression, names)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "source_law": self.source_law,
            "target_law": self.target_law,
            "form": self.form,
            "expression_shape": self.expression_shape,
            "dimensionless_signatures": [
                [str(value) for value in signature]
                for signature in sorted(self.dimensionless_signatures, key=str)
            ],
            "output_role": self.output_role,
            "input_roles": list(self.input_roles),
            "parameter_roles": list(self.parameter_roles),
            "role_bindings": [binding.to_dict() for binding in self.role_bindings],
            "canonical_expression": self.canonical_expression.to_dict(),
            "source_parameter_means": dict(self.source_parameter_means),
            "score": self.score,
            "explanation": self.explanation,
        }


def _align_expression(
    left: Expr, right: Expr,
    var_map: dict[str, str], param_map: dict[str, str],
) -> bool:
    if isinstance(left, Const) and isinstance(right, Const):
        return float(left.value) == float(right.value)
    if isinstance(left, Var) and isinstance(right, Var):
        if left.name in var_map and var_map[left.name] != right.name:
            return False
        if right.name in var_map.values() and left.name not in var_map:
            return False
        var_map[left.name] = right.name
        return True
    if isinstance(left, Param) and isinstance(right, Param):
        if left.name in param_map and param_map[left.name] != right.name:
            return False
        if right.name in param_map.values() and left.name not in param_map:
            return False
        param_map[left.name] = right.name
        return True
    if isinstance(left, Unary) and isinstance(right, Unary):
        return left.op == right.op and _align_expression(
            left.arg, right.arg, var_map, param_map)
    if isinstance(left, Binary) and isinstance(right, Binary):
        return (left.op == right.op
                and _align_expression(left.left, right.left, var_map, param_map)
                and _align_expression(left.right, right.right, var_map, param_map))
    return False


def _rename_to_roles(expr: Expr, var_roles: dict[str, str],
                     param_roles: dict[str, str]) -> Expr:
    if isinstance(expr, Var):
        return Var(var_roles.get(expr.name, expr.name))
    if isinstance(expr, Param):
        return Param(param_roles.get(expr.name, expr.name))
    if isinstance(expr, Const):
        return expr
    if isinstance(expr, Unary):
        return Unary(expr.op, _rename_to_roles(expr.arg, var_roles, param_roles))
    if isinstance(expr, Binary):
        return Binary(expr.op,
                      _rename_to_roles(expr.left, var_roles, param_roles),
                      _rename_to_roles(expr.right, var_roles, param_roles))
    return expr


def _rename_roles(expr: Expr, role_names: dict[str, str]) -> Expr:
    if isinstance(expr, Var):
        return Var(role_names.get(expr.name, expr.name))
    if isinstance(expr, Param):
        return Param(role_names.get(expr.name, expr.name))
    if isinstance(expr, Const):
        return expr
    if isinstance(expr, Unary):
        return Unary(expr.op, _rename_roles(expr.arg, role_names))
    if isinstance(expr, Binary):
        return Binary(expr.op,
                      _rename_roles(expr.left, role_names),
                      _rename_roles(expr.right, role_names))
    return expr


def _law_pairs(source: Mechanism, target: Mechanism) -> list[tuple[Law, Law]]:
    pairs: list[tuple[Law, Law]] = []
    for source_law in source.laws:
        if len(source_law.outputs) != 1:
            continue
        source_expr = source_law.expressions[source_law.outputs[0]]
        shape = _expression_shape(source_expr)
        for target_law in target.laws:
            if len(target_law.outputs) != 1:
                continue
            if source_law.form != target_law.form:
                continue
            target_expr = target_law.expressions[target_law.outputs[0]]
            if _expression_shape(target_expr) == shape:
                pairs.append((source_law, target_law))
    return pairs


def build_shared_principle(
    source: Mechanism, target: Mechanism, shared: SharedStructure,
    min_score: float = 0.5,
) -> SharedPrinciple | None:
    """Build a role-level principle from two mechanisms and their shared structure.

    Returns ``None`` when the structural evidence is superficial or when the
    expression trees cannot be aligned exactly.
    """
    if shared.score < min_score:
        return None
    if not shared.common_law_forms or not shared.common_expression_shapes:
        return None
    if not (shared.common_motif_kinds or shared.common_dimensionless_signatures):
        return None
    if shared.qualitative_measured and not shared.common_qualitative_behaviors:
        return None
    for source_law, target_law in _law_pairs(source, target):
        if len(source_law.outputs) != 1 or len(target_law.outputs) != 1:
            continue
        source_expr = source_law.expressions[source_law.outputs[0]]
        target_expr = target_law.expressions[target_law.outputs[0]]
        var_map: dict[str, str] = {}
        param_map: dict[str, str] = {}
        if not _align_expression(source_expr, target_expr, var_map, param_map):
            continue
        if set(var_map) != set(source_law.inputs):
            continue
        if set(var_map.values()) != set(target_law.inputs):
            continue
        if set(param_map) != set(source_law.params):
            continue
        if set(param_map.values()) != set(target_law.params):
            continue
        input_roles = [f"input_{index}" for index in range(len(source_law.inputs))]
        parameter_roles = [f"parameter_{index}"
                           for index in range(len(source_law.params))]
        var_roles = {name: role for name, role in zip(source_law.inputs, input_roles)}
        param_roles = {name: role
                       for name, role in zip(source_law.params, parameter_roles)}
        bindings = [RoleBinding("output", source_law.outputs[0], target_law.outputs[0])]
        bindings.extend(RoleBinding(role, source_name, var_map[source_name])
                        for role, source_name in zip(input_roles, source_law.inputs))
        bindings.extend(RoleBinding(role, source_name, param_map[source_name])
                        for role, source_name in zip(parameter_roles, source_law.params))
        parameter_means = {
            role: float(np.atleast_1d(source_law.params[name].mean())[0])
            for role, name in zip(parameter_roles, source_law.params)
        }
        canonical = _rename_to_roles(source_expr, var_roles, param_roles)
        identifier = (f"principle_{source.id}_{target.id}_"
                      f"{source_law.name}_{target_law.name}")
        explanation = (
            f"{source_law.form} aligned: {source.id}:{source_law.name} "
            f"({source_law.inputs} -> {source_law.outputs[0]}) ~ "
            f"{target.id}:{target_law.name} "
            f"({target_law.inputs} -> {target_law.outputs[0]})")
        return SharedPrinciple(
            id=identifier,
            source_id=source.id,
            target_id=target.id,
            source_law=source_law.name,
            target_law=target_law.name,
            form=source_law.form,
            expression_shape=_expression_shape(source_expr),
            dimensionless_signatures=set(shared.common_dimensionless_signatures),
            output_role="output",
            input_roles=input_roles,
            parameter_roles=parameter_roles,
            role_bindings=bindings,
            canonical_expression=canonical,
            source_parameter_means=parameter_means,
            score=shared.score,
            explanation=explanation,
        )
    return None
