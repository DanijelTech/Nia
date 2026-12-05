"""Qualitative mechanism induction: signs and monotonicity, not equations.

A qualitative mechanism states that one quantity moves another up, down or not
at all.  It is a weaker claim than a quantitative law, so it is explicitly
labelled as a marginal monotonic association rather than an identified causal
effect.  It can still be falsified on new data, which is what makes it a
mechanism hypothesis instead of a summary.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from ..core.mechanism import (
    Entity, Mechanism, QualitativeRelation, ValidityCondition,
)


def _scale(values: np.ndarray) -> float:
    return max(float(np.max(np.abs(values))), 1.0)


def monotonic_sign(x: np.ndarray, y: np.ndarray,
                   min_consistency: float = 0.8) -> tuple[str, float, int]:
    """Classify the monotone sign of ``y`` along sorted ``x``.

    Returns ``(sign, consistency, pairs)`` where sign is ``+``, ``-``, ``0``
    or ``?``.  Ties in ``x`` are ignored; a sign is claimed only when one
    behaviour covers at least ``min_consistency`` of the comparable pairs.
    """
    if min_consistency <= 0.0 or min_consistency > 1.0:
        raise ValueError("min_consistency must lie in (0, 1]")
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    if x.size != y.size:
        raise ValueError("x and y must have the same length")
    if x.size < 3:
        return "?", 0.0, 0
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("qualitative induction needs finite values")
    order = np.argsort(x, kind="stable")
    ordered_x = x[order]
    ordered_y = y[order]
    dx = np.diff(ordered_x)
    dy = np.diff(ordered_y)
    comparable = np.abs(dx) > 1e-12 * _scale(ordered_x)
    dy = dy[comparable]
    if dy.size == 0:
        return "?", 0.0, 0
    tolerance = 1e-12 * _scale(ordered_y)
    positive = int(np.sum(dy > tolerance))
    negative = int(np.sum(dy < -tolerance))
    neutral = int(np.sum(np.abs(dy) <= tolerance))
    total = positive + negative + neutral
    fractions = (positive / total, negative / total, neutral / total)
    if fractions[0] >= min_consistency:
        return "+", fractions[0], total
    if fractions[1] >= min_consistency:
        return "-", fractions[1], total
    if fractions[2] >= min_consistency:
        return "0", fractions[2], total
    return "?", max(fractions), total


def induce_qualitative_relations(
    data: Mapping[str, np.ndarray],
    inputs: Sequence[str],
    target: str,
    *,
    min_consistency: float = 0.8,
    min_samples: int = 10,
) -> list[QualitativeRelation]:
    """Induce marginal monotone signs from one dataset."""
    if min_samples < 3:
        raise ValueError("min_samples must be at least 3")
    if target not in data:
        raise KeyError(f"data has no target column {target!r}")
    y = np.asarray(data[target], dtype=float)
    relations: list[QualitativeRelation] = []
    for name in inputs:
        if name not in data:
            raise KeyError(f"data has no input column {name!r}")
        x = np.asarray(data[name], dtype=float)
        if x.size < min_samples:
            continue
        sign, consistency, _ = monotonic_sign(x, y, min_consistency)
        if sign == "?":
            continue
        relations.append(QualitativeRelation(
            source=name, target=target, sign=sign,
            confidence=consistency, method="marginal_monotonic"))
    return relations


def induce_qualitative_mechanism(
    data: Mapping[str, np.ndarray],
    inputs: Sequence[str],
    target: str,
    *,
    mechanism_id: str,
    domain: str,
    min_consistency: float = 0.8,
    min_samples: int = 10,
) -> Mechanism | None:
    """Build a law-less qualitative mechanism, or ``None`` without a sign."""
    relations = induce_qualitative_relations(
        data, inputs, target, min_consistency=min_consistency,
        min_samples=min_samples)
    if not relations:
        return None
    entities = [Entity(name) for name in dict.fromkeys([*inputs, target])]
    conditions: list[ValidityCondition] = []
    for name in inputs:
        if name not in data:
            continue
        values = np.asarray(data[name], dtype=float)
        if values.size == 0:
            continue
        low = float(np.min(values))
        high = float(np.max(values))
        if high > low:
            conditions.append(ValidityCondition.in_range(name, low, high))
    descriptions = ", ".join(
        f"sign({relation.source} -> {relation.target}) = {relation.sign}"
        for relation in relations)
    return Mechanism(
        id=mechanism_id,
        name=f"Qualitative mechanism for {target}",
        domain=domain,
        description=f"Qualitative causal structure: {descriptions}",
        entities=entities,
        laws=[],
        causal_edges=[(relation.source, relation.target)
                      for relation in relations],
        qualitative_relations=relations,
        math_description=descriptions,
        validity_conditions=conditions,
        limitations=[
            "qualitative only: marginal monotone signs, not an identified "
            "causal effect and not a quantitative law",
            "no algebraic law; quantitative predictions are unavailable",
        ],
    )


@dataclass(frozen=True)
class QualitativeViolation:
    source: str
    target: str
    declared_sign: str
    observed_sign: str
    declared_consistency: float
    observed_consistency: float
    pairs: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "declared_sign": self.declared_sign,
            "observed_sign": self.observed_sign,
            "declared_consistency": self.declared_consistency,
            "observed_consistency": self.observed_consistency,
            "pairs": self.pairs,
        }


@dataclass
class QualitativeFalsificationReport:
    violations: list[QualitativeViolation] = field(default_factory=list)
    checked: int = 0
    passed: bool = False
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checked": self.checked,
            "violations": [violation.to_dict()
                           for violation in self.violations],
            "explanation": self.explanation,
        }


def falsify_qualitative_against_data(
    mechanism: Mechanism,
    data: Mapping[str, np.ndarray],
    *,
    threshold: float = 0.8,
    min_samples: int = 5,
) -> QualitativeFalsificationReport:
    """Check every declared sign on new data."""
    violations: list[QualitativeViolation] = []
    checked = 0
    for relation in mechanism.qualitative_relations:
        if relation.sign not in {"+", "-", "0"}:
            continue
        if relation.source not in data or relation.target not in data:
            violations.append(QualitativeViolation(
                relation.source, relation.target, relation.sign, "missing",
                relation.confidence, 0.0, 0))
            continue
        x = np.asarray(data[relation.source], dtype=float)
        y = np.asarray(data[relation.target], dtype=float)
        if x.size < min_samples:
            continue
        sign, consistency, pairs = monotonic_sign(x, y, threshold)
        checked += 1
        if sign != relation.sign or consistency < threshold:
            violations.append(QualitativeViolation(
                relation.source, relation.target, relation.sign, sign,
                relation.confidence, consistency, pairs))
    if checked == 0:
        return QualitativeFalsificationReport(
            violations, checked, False,
            "no qualitative relation had enough comparable observations")
    passed = not violations
    explanation = ("every declared qualitative sign held on new data"
                   if passed else
                   f"{len(violations)} qualitative sign(s) failed on new data")
    return QualitativeFalsificationReport(violations, checked, passed,
                                          explanation)
