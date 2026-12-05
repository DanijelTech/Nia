"""Mechanism compression: remove redundant neutral parameters.

The vision requires the smallest internal model that preserves explanatory,
predictive, causal, interventional and transfer capability.  This module
implements the first, conservative compression step: a parameter whose 95%
credible interval contains a neutral value (1 for multiplication/power, 0 for
addition) and which is used only in that neutral role is removed.  A candidate
is accepted only if it is structurally smaller and its predictions agree with
the original on a design grid derived from the mechanism's validity
conditions.

Causal edges, entities, evidence and predictions are preserved.  Parameter
removal cannot change the causal graph; the design check is the guard against
silently changing the law.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np

from ..expression import Binary, Const, Expr, Param, Unary
from .mechanism import Law, Mechanism


@dataclass
class CompressionResult:
    """Outcome of one mechanism-compression attempt."""

    original: Mechanism
    mechanism: Mechanism
    accepted: bool
    original_complexity: int
    compressed_complexity: int
    removed_parameters: list[str] = field(default_factory=list)
    max_relative_error: float | None = None
    design_points: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "mechanism_id": self.mechanism.id,
            "original_complexity": self.original_complexity,
            "compressed_complexity": self.compressed_complexity,
            "removed_parameters": list(self.removed_parameters),
            "max_relative_error": self.max_relative_error,
            "design_points": self.design_points,
            "notes": list(self.notes),
        }


def _neutral_count(expr: Expr, name: str, value: float) -> tuple[int, int]:
    """Return (neutral uses, total uses) of ``Param(name)`` in ``expr``."""
    if isinstance(expr, Param):
        return 0, 1
    if isinstance(expr, (Const,)):
        return 0, 0
    if isinstance(expr, Unary):
        return _neutral_count(expr.arg, name, value)
    if isinstance(expr, Binary):
        left_neutral, left_total = _neutral_count(expr.left, name, value)
        right_neutral, right_total = _neutral_count(expr.right, name, value)
        neutral = left_neutral + right_neutral
        total = left_total + right_total
        left_is_param = isinstance(expr.left, Param) and expr.left.name == name
        right_is_param = isinstance(expr.right, Param) and expr.right.name == name
        if value == 1.0 and expr.op == "mul":
            neutral += int(left_is_param) + int(right_is_param)
        elif value == 1.0 and expr.op == "pow":
            neutral += int(right_is_param)
        elif value == 0.0 and expr.op == "add":
            neutral += int(left_is_param) + int(right_is_param)
        return neutral, total
    # Var and any future leaf with no parameters.
    return 0, 0


def _removable_parameters(law: Law) -> dict[str, float]:
    """Map parameter name -> neutral value for parameters safe to remove."""
    removable: dict[str, float] = {}
    for name, distribution in law.params.items():
        interval = np.asarray(distribution.credible_interval(0.95), dtype=float)
        if interval.shape != (1, 2):
            continue
        low, high = float(interval[0, 0]), float(interval[0, 1])
        for value in (1.0, 0.0):
            if not (low <= value <= high):
                continue
            neutral = 0
            total = 0
            for expression in law.expressions.values():
                n, t = _neutral_count(expression, name, value)
                neutral += n
                total += t
            if total > 0 and neutral == total:
                removable[name] = value
                break
    return removable


def _simplify_expression(expr: Expr, removable: dict[str, float]) -> Expr:
    """Remove neutral parameter nodes; leftover neutral params become constants."""
    if isinstance(expr, Param):
        return expr
    if isinstance(expr, (Const,)):
        return expr
    if isinstance(expr, Unary):
        return Unary(expr.op, _simplify_expression(expr.arg, removable))
    if isinstance(expr, Binary):
        left = _simplify_expression(expr.left, removable)
        right = _simplify_expression(expr.right, removable)
        if expr.op == "mul":
            if isinstance(expr.left, Param) and expr.left.name in removable:
                return right
            if isinstance(expr.right, Param) and expr.right.name in removable:
                return left
        elif expr.op == "add":
            if isinstance(expr.left, Param) and expr.left.name in removable:
                return right
            if isinstance(expr.right, Param) and expr.right.name in removable:
                return left
        elif expr.op == "pow":
            if isinstance(expr.right, Param) and expr.right.name in removable:
                return left
        return Binary(expr.op, left, right)
    return expr


def _replace_neutral_params(expr: Expr, removable: dict[str, float]) -> Expr:
    if isinstance(expr, Param):
        if expr.name in removable:
            return Const(removable[expr.name])
        return expr
    if isinstance(expr, Const):
        return expr
    if isinstance(expr, Unary):
        return Unary(expr.op, _replace_neutral_params(expr.arg, removable))
    if isinstance(expr, Binary):
        return Binary(expr.op, _replace_neutral_params(expr.left, removable),
                      _replace_neutral_params(expr.right, removable))
    return expr


def design_points(mechanism: Mechanism) -> list[dict[str, float]]:
    """Build a small design grid from the mechanism's validity conditions."""
    produced = {output for law in mechanism.laws for output in law.outputs}
    inputs = sorted({name for law in mechanism.laws for name in law.inputs
                     if name not in produced})
    if not inputs:
        return [{}]
    axes: list[list[float]] = []
    for name in inputs:
        condition = next((condition for condition in mechanism.validity_conditions
                          if condition.variable == name), None)
        if condition is None:
            # Cannot verify compression over an undeclared validity region.
            return []
        if (condition.kind == "range"
                and condition.low is not None and condition.high is not None):
            low, high = float(condition.low), float(condition.high)
            axes.append([low, 0.5 * (low + high), high])
        elif condition.kind == "positive":
            axes.append([0.5, 1.0, 2.0])
        else:
            return []
    return [dict(zip(inputs, values)) for values in product(*axes)][:125]


def prediction_error(original: Mechanism, candidate: Mechanism,
                      design: list[dict[str, float]], rtol: float,
                      atol: float) -> tuple[float | None, int]:
    max_error = 0.0
    checked = 0
    for point in design:
        original_result = original.predict(point)
        candidate_result = candidate.predict(point)
        if not original_result.valid or not candidate_result.valid:
            continue
        common = set(original_result.values) & set(candidate_result.values)
        for output in sorted(common):
            left = original_result.values[output]
            right = candidate_result.values[output]
            scale = max(abs(left), abs(right), atol)
            error = abs(left - right) / scale
            max_error = max(max_error, error)
            checked += 1
    if checked == 0:
        return None, 0
    return max_error, checked


def compress_mechanism(
    mechanism: Mechanism,
    design: list[dict[str, float]] | None = None,
    rtol: float = 1e-2,
    atol: float = 1e-9,
) -> CompressionResult:
    """Attempt to remove redundant neutral parameters from ``mechanism``.

    The candidate is accepted only when it is smaller and its predictions agree
    with the original on every checked design point.  A failed attempt returns
    the original mechanism unchanged.
    """
    if rtol < 0.0 or atol < 0.0:
        raise ValueError("rtol and atol must be non-negative")
    original_complexity = mechanism.complexity()
    candidate_laws: list[Law] = []
    removed: list[str] = []
    for law in mechanism.laws:
        removable = _removable_parameters(law)
        if not removable:
            candidate_laws.append(law)
            continue
        expressions = {
            output: _replace_neutral_params(
                _simplify_expression(expression, removable), removable)
            for output, expression in law.expressions.items()
        }
        params = {name: distribution for name, distribution in law.params.items()
                  if name not in removable}
        candidate_laws.append(Law(
            law.name, list(law.inputs), list(law.outputs), expressions, params,
            form=law.form, kind=law.kind,
            description="; ".join(str(expressions[output]) for output in law.outputs)
            if law.outputs else law.description,
        ))
        removed.extend(f"{law.name}.{name}" for name in removable)

    if not removed:
        return CompressionResult(
            mechanism, mechanism, False, original_complexity, original_complexity,
            notes=["no parameter is used only in a neutral role with a neutral value in its 95% interval"])

    remaining_params = {name for law in candidate_laws for name in law.params}
    known = mechanism.entity_names() | {output for law in candidate_laws for output in law.outputs}
    unit_map = {name: unit for name, unit in mechanism.unit_map.items()
                if name in known or name in remaining_params}
    candidate = Mechanism(
        id=mechanism.id,
        name=mechanism.name,
        domain=mechanism.domain,
        description=f"{mechanism.description} [compressed]",
        entities=list(mechanism.entities),
        relations=list(mechanism.relations),
        laws=candidate_laws,
        causal_edges=list(mechanism.causal_edges),
        qualitative_relations=list(mechanism.qualitative_relations),
        invariants=list(mechanism.invariants),
        symmetries=list(mechanism.symmetries),
        math_description=mechanism.math_description,
        initial_conditions=dict(mechanism.initial_conditions),
        boundary_conditions=dict(mechanism.boundary_conditions),
        validity_conditions=list(mechanism.validity_conditions),
        predictions=list(mechanism.predictions),
        evidence_ids=list(mechanism.evidence_ids),
        limitations=list(mechanism.limitations),
        counter_evidence=list(mechanism.counter_evidence),
        revision=mechanism.revision,
        status=mechanism.status,
        supersedes=mechanism.supersedes,
        invalidated_by=mechanism.invalidated_by,
        unit_map=unit_map,
        abstraction_level=mechanism.abstraction_level,
        derived_from=list(mechanism.derived_from),
        residual_sd=mechanism.residual_sd,
    )
    problems = candidate.validate()
    if problems:
        return CompressionResult(
            mechanism, mechanism, False, original_complexity,
            candidate.complexity(), removed_parameters=removed,
            notes=[f"compressed candidate is malformed: {problems}"])
    if candidate.complexity() >= original_complexity:
        return CompressionResult(
            mechanism, mechanism, False, original_complexity,
            candidate.complexity(), removed_parameters=removed,
            notes=["compression did not reduce complexity"])

    points = design_points(mechanism) if design is None else list(design)
    max_error, checked = prediction_error(mechanism, candidate, points, rtol, atol)
    if max_error is None:
        return CompressionResult(
            mechanism, mechanism, False, original_complexity,
            candidate.complexity(), removed_parameters=removed,
            notes=["no valid design point was available to verify the compression"])
    if max_error > rtol:
        return CompressionResult(
            mechanism, mechanism, False, original_complexity,
            candidate.complexity(), removed_parameters=removed,
            max_relative_error=max_error, design_points=checked,
            notes=[f"prediction error {max_error:.3g} exceeds tolerance {rtol:g}"])

    candidate.limitations.append(
        f"compressed by removing parameters {sorted(removed)}; verified on "
        f"{checked} design predictions with max relative error {max_error:.3g}")
    return CompressionResult(
        mechanism, candidate, True, original_complexity, candidate.complexity(),
        removed_parameters=removed, max_relative_error=max_error,
        design_points=checked,
        notes=["neutral parameters removed and predictions verified"])
