"""Diagnose when the current representation is too small.

The diagnosis is explicit and conservative.  It says "adequate", "ambiguous"
or "insufficient"; it proposes concrete representation changes (more data,
interaction terms, squared terms, trigonometric terms, more parameters, another
operator) and never fabricates a law.  A change is a proposal until an operator
is refitted and validated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Mapping, Sequence

import numpy as np

from ..expression import Binary, Const, Expr, Var, substitute
from .competence import CompetenceModel, Regime


@dataclass(frozen=True)
class RepresentationAttempt:
    operator: str
    success: bool
    quality: float
    form: str = ""
    residual_std: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.operator:
            raise ValueError("attempt operator must not be empty")
        if not 0.0 <= self.quality <= 1.0:
            raise ValueError("attempt quality must lie in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator": self.operator,
            "success": self.success,
            "quality": self.quality,
            "form": self.form,
            "residual_std": self.residual_std,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class RepresentationChange:
    kind: str
    description: str
    rationale: str
    priority: float
    details: dict[str, Any] = field(default_factory=dict)

    VALID_KINDS = frozenset({
        "collect_more_data", "add_interactions", "add_squared",
        "add_nonlinear_terms", "add_trig", "increase_parameters",
        "try_alternative_operator", "refine_representation",
        "run_operator_sweep", "new_measurement",
    })

    def __post_init__(self) -> None:
        if self.kind not in self.VALID_KINDS:
            raise ValueError(f"unknown representation change {self.kind!r}")
        if not 0.0 <= self.priority <= 1.0:
            raise ValueError("representation change priority must lie in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "description": self.description,
            "rationale": self.rationale,
            "priority": self.priority,
            "details": dict(self.details),
        }


@dataclass
class RepresentationDiagnosis:
    status: str
    reason: str
    regime: Regime | None
    attempts: list[RepresentationAttempt] = field(default_factory=list)
    changes: list[RepresentationChange] = field(default_factory=list)
    competence: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "regime": None if self.regime is None else self.regime.to_dict(),
            "attempts": [attempt.to_dict() for attempt in self.attempts],
            "changes": [change.to_dict() for change in self.changes],
            "competence": self.competence,
        }


def _change(kind: str, description: str, rationale: str,
            priority: float, details: Mapping[str, Any] | None = None) -> RepresentationChange:
    return RepresentationChange(kind, description, rationale, priority,
                                dict(details or {}))


def diagnose_representation(
    data: Mapping[str, np.ndarray],
    target: str,
    *,
    inputs: Sequence[str] | None = None,
    attempts: Sequence[RepresentationAttempt] | None = None,
    competence: CompetenceModel | None = None,
    min_quality: float = 0.9,
) -> RepresentationDiagnosis:
    if not 0.0 < min_quality <= 1.0:
        raise ValueError("min_quality must lie in (0, 1]")
    regime = Regime.from_data(data, target, inputs=inputs)
    attempt_list = list(attempts or [])
    best_quality = max((attempt.quality for attempt in attempt_list), default=0.0)
    if any(attempt.success and attempt.quality >= min_quality
           for attempt in attempt_list):
        return RepresentationDiagnosis(
            "adequate",
            f"best representation quality {best_quality:.3g} meets "
            f"min_quality {min_quality:g}",
            regime, attempt_list)
    if not attempt_list:
        return RepresentationDiagnosis(
            "ambiguous",
            "no representation attempt is available",
            regime, attempt_list,
            [_change(
                "run_operator_sweep",
                "run the operator sweep before changing representation",
                "the system cannot claim the grammar is too small without an attempt",
                0.9)])
    changes: list[RepresentationChange] = []
    if best_quality >= 0.5:
        changes.append(_change(
            "refine_representation",
            "refine the current representation",
            f"best quality {best_quality:.3g} is partial, not absent",
            0.7))
    if regime.n_rows < 30:
        changes.append(_change(
            "collect_more_data",
            "collect more rows",
            f"only {regime.n_rows} finite rows are available",
            0.9))
    if regime.missing_fraction > 0.0:
        changes.append(_change(
            "new_measurement",
            "repair missing measurements",
            f"{regime.missing_fraction:.1%} of the regime values are missing",
            0.9))
    if regime.n_inputs >= 2 and regime.max_abs_correlation < 0.5:
        changes.append(_change(
            "add_interactions",
            "add pairwise interaction terms",
            "no single input correlates strongly with the target",
            0.8))
    if regime.linearity > 0.3:
        changes.append(_change(
            "add_nonlinear_terms",
            "add squared and interaction terms",
            f"a linear fit explains only R2={regime.linearity:.3g}",
            0.8))
    if regime.target_variation > 0.1 and regime.max_abs_correlation < 0.9:
        changes.append(_change(
            "add_trig",
            "enable trigonometric templates",
            "the target varies without a single dominant linear input",
            0.6))
    changes.append(_change(
        "increase_parameters",
        "increase the template parameter budget",
        "the current representation has not reached the quality threshold",
        0.5))
    competence_report = None
    if competence is not None:
        competence_report = competence.report(regime)
        best = competence_report.get("best")
        if not best or best.get("probability", 0.0) < 0.5:
            changes.append(_change(
                "try_alternative_operator",
                "try an alternative discovery operator",
                "the competence model has no confident operator for this regime",
                0.8))
    else:
        changes.append(_change(
            "try_alternative_operator",
            "try an alternative discovery operator",
            "no competence evidence is available for this regime",
            0.7))
    unique: dict[str, RepresentationChange] = {}
    for change in changes:
        current = unique.get(change.kind)
        if current is None or change.priority > current.priority:
            unique[change.kind] = change
    ordered = sorted(unique.values(), key=lambda item: (-item.priority, item.kind))
    return RepresentationDiagnosis(
        "insufficient",
        f"best representation quality {best_quality:.3g} is below "
        f"min_quality {min_quality:g}",
        regime, attempt_list, ordered, competence_report)


def representation_profile(
    changes: Sequence[RepresentationChange],
) -> dict[str, Any]:
    kinds = {change.kind for change in changes}
    return {
        "max_params": 4 if "increase_parameters" in kinds else 3,
        "include_trig": "add_trig" in kinds or "add_nonlinear_terms" in kinds,
        "interactions": bool(kinds & {"add_interactions", "add_nonlinear_terms"}),
        "squared": bool(kinds & {"add_squared", "add_nonlinear_terms"}),
    }


def build_derived_data(
    data: Mapping[str, np.ndarray],
    target: str,
    inputs: Sequence[str],
    changes: Sequence[RepresentationChange],
) -> tuple[dict[str, np.ndarray], dict[str, Expr]]:
    """Build derived variables and a map back to the original inputs."""
    kinds = {change.kind for change in changes}
    variables: dict[str, np.ndarray] = {
        name: np.asarray(data[name], dtype=float) for name in inputs}
    derived: dict[str, Expr] = {}
    if kinds & {"add_interactions", "add_nonlinear_terms"}:
        for left, right in combinations(inputs, 2):
            name = f"{left}*{right}"
            variables[name] = variables[left] * variables[right]
            derived[name] = Binary("mul", Var(left), Var(right))
    if kinds & {"add_squared", "add_nonlinear_terms"}:
        for name in inputs:
            key = f"{name}^2"
            variables[key] = variables[name] ** 2
            derived[key] = Binary("pow", Var(name), Const(2.0))
    return variables, derived


def rewrite_to_original(expression: Expr,
                        derived: Mapping[str, Expr]) -> Expr:
    return substitute(expression, derived)
