"""The mechanism: NIA's atomic unit of knowledge.

A mechanism carries entities, relations, executable laws, causal edges, the
mathematical description, boundary conditions, validity conditions,
falsifiable predictions, evidence, parameter uncertainty and limitations.
Everything is serialisable so a mechanism can move between memory tiers and
stay executable after reload.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..expression import Expr
from ..serialization import dist_from_dict as _dist_from_dict
from ..serialization import dist_to_dict as _dist_to_dict
from ..uncertainty import Distribution
from .invariants import Invariant, Symmetry

if TYPE_CHECKING:
    from .compression import CompressionResult


@dataclass
class Property:
    name: str
    unit: str = ""
    distribution: Distribution | None = None


@dataclass
class Entity:
    name: str
    properties: dict[str, Property] = field(default_factory=dict)


@dataclass
class Relation:
    source: str
    target: str
    kind: str
    params: dict[str, Any] = field(default_factory=dict)


def _entity_signature(entity: "Entity") -> tuple[str, tuple[tuple[str, str, str], ...]]:
    """Structural entity key that works for non-dataclass distributions."""
    return (
        entity.name,
        tuple(sorted(
            (name, prop.unit,
             repr(_dist_to_dict(prop.distribution))
             if prop.distribution is not None else "")
            for name, prop in entity.properties.items()
        )),
    )


@dataclass(frozen=True)
class QualitativeRelation:
    """A qualitative causal sign: source moves target up, down or not at all."""

    source: str
    target: str
    sign: str  # "+" | "-" | "0" | "?"
    confidence: float = 1.0
    method: str = "marginal_monotonic"

    VALID_SIGNS = frozenset({"+", "-", "0", "?"})

    def __post_init__(self) -> None:
        if self.sign not in self.VALID_SIGNS:
            raise ValueError(f"unknown qualitative sign {self.sign!r}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("qualitative confidence must lie in [0, 1]")
        if self.source == self.target:
            raise ValueError("a qualitative relation cannot be self-referential")

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "target": self.target,
                "sign": self.sign, "confidence": self.confidence,
                "method": self.method}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "QualitativeRelation":
        return QualitativeRelation(
            source=str(d["source"]), target=str(d["target"]),
            sign=str(d["sign"]), confidence=float(d.get("confidence", 1.0)),
            method=str(d.get("method", "marginal_monotonic")))


@dataclass
class ValidityCondition:
    """A machine-checkable precondition for a mechanism's validity."""

    kind: str  # "range" | "positive" | "context_equals" | "context_in"
    description: str
    variable: str | None = None
    low: float | None = None
    high: float | None = None
    context_key: str | None = None
    context_value: Any = None

    def check(self, context: dict[str, Any]) -> bool:
        if self.kind == "range":
            if self.variable not in context:
                return False
            v = context[self.variable]
            return (self.low is None or v >= self.low) and (self.high is None or v <= self.high)
        if self.kind == "positive":
            return self.variable in context and context[self.variable] > 0
        if self.kind == "context_equals":
            return self.context_key in context and context[self.context_key] == self.context_value
        if self.kind == "context_in":
            return self.context_key in context and context[self.context_key] in self.context_value
        raise ValueError(f"unknown validity kind {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "description": self.description,
                "variable": self.variable, "low": self.low, "high": self.high,
                "context_key": self.context_key, "context_value": self.context_value}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "ValidityCondition":
        return ValidityCondition(**d)

    @staticmethod
    def in_range(variable: str, low: float, high: float, description: str = "") -> "ValidityCondition":
        return ValidityCondition("range", description or f"{variable} in [{low}, {high}]",
                                 variable, low, high)

    @staticmethod
    def positive(variable: str, description: str = "") -> "ValidityCondition":
        return ValidityCondition("positive", description or f"{variable} > 0", variable)


@dataclass
class Prediction:
    """A falsifiable forecast produced by a mechanism."""

    statement: str
    inputs: dict[str, float]
    expected: dict[str, float]
    interval: dict[str, tuple[float, float]]
    status: str = "untested"  # "untested" | "supported" | "refuted" | "inconclusive"
    supporting_evidence: list[str] = field(default_factory=list)

    def check(self, observed: dict[str, float]) -> bool:
        checked = 0
        ok = True
        for k, (lo, hi) in self.interval.items():
            if k in observed:
                checked += 1
                if not (lo <= observed[k] <= hi):
                    ok = False
        if checked == 0:
            self.status = "untested"
            return False
        self.status = "supported" if ok else "refuted"
        return ok

    def to_dict(self) -> dict[str, Any]:
        return {"statement": self.statement, "inputs": dict(self.inputs),
                "expected": dict(self.expected),
                "interval": {k: list(v) for k, v in self.interval.items()},
                "status": self.status, "supporting_evidence": list(self.supporting_evidence)}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Prediction":
        return Prediction(statement=d["statement"], inputs=dict(d["inputs"]),
                          expected=dict(d["expected"]),
                          interval={k: tuple(v) for k, v in d["interval"].items()},
                          status=d.get("status", "untested"),
                          supporting_evidence=list(d.get("supporting_evidence", [])))


@dataclass
class Law:
    """An executable law; ``expressions`` maps each output to an expression."""

    name: str
    inputs: list[str]
    outputs: list[str]
    expressions: dict[str, Expr]
    params: dict[str, Distribution] = field(default_factory=dict)
    form: str = "generic"
    kind: str = "algebraic"  # "algebraic" | "differential"
    description: str = ""

    def __post_init__(self) -> None:
        if set(self.expressions) != set(self.outputs):
            raise ValueError(
                f"law {self.name!r} expressions {sorted(self.expressions)} "
                f"do not match outputs {sorted(self.outputs)}")
        for out in self.outputs:
            if out not in self.expressions:
                raise ValueError(f"law {self.name!r} missing expression for output {out!r}")
        for name, distribution in self.params.items():
            if np.atleast_1d(distribution.mean()).size != 1:
                raise ValueError(
                    f"law {self.name!r} parameter {name!r} must be scalar")

    def param_means(self) -> dict[str, float]:
        return {k: float(np.atleast_1d(v.mean())[0]) for k, v in self.params.items()}

    def evaluate(self, inputs: dict[str, float],
                 params: dict[str, float] | None = None) -> dict[str, float]:
        env: dict[str, Any] = dict(inputs)
        env.update(self.param_means() if params is None else params)
        return {out: float(np.asarray(self.expressions[out].evaluate(env))) for out in self.outputs}

    def complexity(self) -> int:
        return sum(e.complexity() for e in self.expressions.values()) + len(self.params)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "inputs": list(self.inputs), "outputs": list(self.outputs),
                "expressions": {k: v.to_dict() for k, v in self.expressions.items()},
                "params": {k: _dist_to_dict(v) for k, v in self.params.items()},
                "form": self.form, "kind": self.kind, "description": self.description}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Law":
        params: dict[str, Distribution] = {}
        for name, raw in d.get("params", {}).items():
            dist = _dist_from_dict(raw)
            if dist is not None:
                params[name] = dist
        return Law(name=d["name"], inputs=list(d["inputs"]), outputs=list(d["outputs"]),
                   expressions={k: Expr.from_dict(v) for k, v in d["expressions"].items()},
                   params=params,
                   form=d.get("form", "generic"), kind=d.get("kind", "algebraic"),
                   description=d.get("description", ""))


@dataclass
class PredictionResult:
    values: dict[str, float]
    valid: bool
    violations: list[str]
    law_order: list[str]


@dataclass(frozen=True)
class DeeperExplanation:
    """Result of deriving a mechanism's prediction from deeper mechanisms.

    ``agreed`` is true only when every deeper candidate that covers the
    mechanism's outputs reproduces them within ``rtol``.  ``source_ids`` names
    the mechanisms that were actually used, never an assumed parent.
    """

    values: dict[str, float]
    source_ids: list[str]
    agreement: float
    agreed: bool
    reason: str
    checked_outputs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"values": dict(self.values), "source_ids": list(self.source_ids),
                "agreement": self.agreement, "agreed": self.agreed,
                "reason": self.reason, "checked_outputs": list(self.checked_outputs)}


@dataclass
class FalsifyingCondition:
    """A concrete probe that should expose a weakness of a mechanism.

    The condition is executable: :meth:`evaluate` runs the probe and reports
    whether the mechanism *violated* the expectation.  No probe is generated
    when the mechanism lacks the validity information needed to place it.
    """

    kind: str  # "boundary" | "outside_validity" | "parameter_instability" | "inactive_causal_edge"
    description: str
    inputs: dict[str, float] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)
    overrides: dict[tuple[str, str], float] = field(default_factory=dict)
    output: str | None = None
    source: str | None = None
    target: str | None = None
    sign: str | None = None
    delta: float = 0.0
    tolerance: float = 0.0
    expectation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "description": self.description,
            "inputs": dict(self.inputs),
            "context": dict(self.context),
            "overrides": {f"{law}.{name}": value
                          for (law, name), value in self.overrides.items()},
            "output": self.output,
            "source": self.source,
            "target": self.target,
            "sign": self.sign,
            "delta": self.delta,
            "tolerance": self.tolerance,
            "expectation": self.expectation,
        }

    def evaluate(self, mechanism: "Mechanism") -> "FalsifyingOutcome":
        if self.kind == "boundary":
            try:
                result = mechanism.predict(self.inputs, self.context, strict=True)
            except ValueError as exc:
                return FalsifyingOutcome(
                    self, True, f"boundary prediction failed: {exc}")
            if not result.values:
                return FalsifyingOutcome(
                    self, True, "boundary prediction produced no output")
            if not all(np.isfinite(value) for value in result.values.values()):
                return FalsifyingOutcome(
                    self, True, "boundary prediction is not finite")
            return FalsifyingOutcome(
                self, False, "boundary prediction is defined and finite")
        if self.kind == "outside_validity":
            try:
                mechanism.predict(self.inputs, self.context, strict=True)
            except ValueError:
                return FalsifyingOutcome(
                    self, False,
                    "mechanism correctly refused a point outside its validity")
            return FalsifyingOutcome(
                self, True,
                "mechanism returned a prediction outside its declared validity")
        if self.kind == "parameter_instability":
            if self.output is None or not self.overrides:
                raise ValueError("parameter_instability needs an output and one override")
            try:
                base = mechanism.predict(self.inputs, self.context)
                perturbed, _ = mechanism._run_laws(self.inputs, self.overrides)
            except ValueError as exc:
                return FalsifyingOutcome(
                    self, False, f"probe could not be evaluated: {exc}")
            if self.output not in base.values or self.output not in perturbed:
                return FalsifyingOutcome(
                    self, False,
                    f"probe does not produce {self.output!r}")
            nominal = float(base.values[self.output])
            shifted = float(perturbed[self.output])
            scale = max(abs(nominal), abs(shifted), 1e-12)
            error = abs(shifted - nominal) / scale
            falsified = error > self.tolerance
            detail = (f"relative change {error:.3g} "
                      f"{'exceeds' if falsified else 'stays within'} "
                      f"tolerance {self.tolerance:g}")
            return FalsifyingOutcome(self, falsified, detail)
        if self.kind == "qualitative_violation":
            if self.source is None or self.target is None or self.sign is None:
                raise ValueError(
                    "qualitative_violation needs a source, target and sign")
            point = dict(self.inputs)
            point[self.source] = float(point.get(self.source, 0.0) + self.delta)
            try:
                base = mechanism.predict(self.inputs, self.context)
                shifted_result = mechanism.predict(point, self.context)
            except ValueError as exc:
                return FalsifyingOutcome(
                    self, False, f"probe could not be evaluated: {exc}")
            if (self.target not in base.values
                    or self.target not in shifted_result.values):
                return FalsifyingOutcome(
                    self, False,
                    f"target {self.target!r} is not produced by an algebraic law")
            nominal = float(base.values[self.target])
            change = (float(shifted_result.values[self.target]) - nominal)
            scale = max(abs(nominal), 1e-12)
            relative = change / scale
            if self.sign == "+":
                falsified = relative <= self.tolerance
            elif self.sign == "-":
                falsified = relative >= -self.tolerance
            elif self.sign == "0":
                falsified = abs(relative) > self.tolerance
            else:
                return FalsifyingOutcome(
                    self, False,
                    f"sign {self.sign!r} is not a directional claim")
            detail = (f"relative change {relative:.3g} "
                      f"{'violates' if falsified else 'respects'} "
                      f"sign {self.sign!r} at tolerance {self.tolerance:g}")
            return FalsifyingOutcome(self, falsified, detail)
        if self.kind == "inactive_causal_edge":
            if self.source is None or self.target is None:
                raise ValueError("inactive_causal_edge needs a source and a target")
            point = dict(self.inputs)
            point[self.source] = float(point.get(self.source, 0.0) + self.delta)
            try:
                base = mechanism.predict(self.inputs, self.context)
                shifted_result = mechanism.predict(point, self.context)
            except ValueError as exc:
                return FalsifyingOutcome(
                    self, False, f"probe could not be evaluated: {exc}")
            if (self.target not in base.values
                    or self.target not in shifted_result.values):
                return FalsifyingOutcome(
                    self, False,
                    f"target {self.target!r} is not produced by an algebraic law")
            change = abs(float(shifted_result.values[self.target])
                         - float(base.values[self.target]))
            scale = max(abs(float(base.values[self.target])), 1e-12)
            falsified = change / scale <= self.tolerance
            detail = (f"relative change {change / scale:.3g} "
                      f"{'is inert' if falsified else 'is active'} "
                      f"at tolerance {self.tolerance:g}")
            return FalsifyingOutcome(self, falsified, detail)
        raise ValueError(f"unknown falsifying condition kind {self.kind!r}")


@dataclass(frozen=True)
class FalsifyingOutcome:
    condition: FalsifyingCondition
    falsified: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"condition": self.condition.to_dict(),
                "falsified": self.falsified, "detail": self.detail}


@dataclass
class FalsifyingPlan:
    conditions: list[FalsifyingCondition] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"conditions": [condition.to_dict() for condition in self.conditions],
                "notes": list(self.notes)}

    def evaluate(self, mechanism: "Mechanism") -> list[FalsifyingOutcome]:
        return [condition.evaluate(mechanism) for condition in self.conditions]

@dataclass(frozen=True)
class MechanismDiff:
    """Structured difference between two mechanism revisions."""

    left: str
    right: str
    added_entities: list[str] = field(default_factory=list)
    removed_entities: list[str] = field(default_factory=list)
    added_laws: list[str] = field(default_factory=list)
    removed_laws: list[str] = field(default_factory=list)
    changed_laws: list[str] = field(default_factory=list)
    added_causal_edges: list[tuple[str, str]] = field(default_factory=list)
    removed_causal_edges: list[tuple[str, str]] = field(default_factory=list)
    added_validity_conditions: list[str] = field(default_factory=list)
    removed_validity_conditions: list[str] = field(default_factory=list)
    added_predictions: list[str] = field(default_factory=list)
    removed_predictions: list[str] = field(default_factory=list)
    parameter_changes: dict[str, tuple[float, float]] = field(
        default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not any((
            self.added_entities, self.removed_entities,
            self.added_laws, self.removed_laws, self.changed_laws,
            self.added_causal_edges, self.removed_causal_edges,
            self.added_validity_conditions, self.removed_validity_conditions,
            self.added_predictions, self.removed_predictions,
            self.parameter_changes,
        ))

    def to_dict(self) -> dict[str, Any]:
        return {
            "left": self.left,
            "right": self.right,
            "is_empty": self.is_empty,
            "added_entities": list(self.added_entities),
            "removed_entities": list(self.removed_entities),
            "added_laws": list(self.added_laws),
            "removed_laws": list(self.removed_laws),
            "changed_laws": list(self.changed_laws),
            "added_causal_edges": [list(edge) for edge in self.added_causal_edges],
            "removed_causal_edges": [list(edge) for edge in self.removed_causal_edges],
            "added_validity_conditions": list(self.added_validity_conditions),
            "removed_validity_conditions": list(self.removed_validity_conditions),
            "added_predictions": list(self.added_predictions),
            "removed_predictions": list(self.removed_predictions),
            "parameter_changes": {
                name: list(change)
                for name, change in self.parameter_changes.items()
            },
        }


@dataclass
class Mechanism:
    id: str
    name: str
    domain: str
    description: str = ""
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    laws: list[Law] = field(default_factory=list)
    causal_edges: list[tuple[str, str]] = field(default_factory=list)
    qualitative_relations: list[QualitativeRelation] = field(default_factory=list)
    invariants: list[Invariant] = field(default_factory=list)
    symmetries: list[Symmetry] = field(default_factory=list)
    math_description: str = ""
    initial_conditions: dict[str, float] = field(default_factory=dict)
    boundary_conditions: dict[str, float] = field(default_factory=dict)
    validity_conditions: list[ValidityCondition] = field(default_factory=list)
    predictions: list[Prediction] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    counter_evidence: list[str] = field(default_factory=list)
    revision: int = 1
    status: str = "active"  # "active" | "invalidated" | "superseded"
    supersedes: str | None = None
    invalidated_by: str | None = None
    unit_map: dict[str, str] = field(default_factory=dict)
    abstraction_level: int = 0
    derived_from: list[str] = field(default_factory=list)
    residual_sd: float = 0.0

    def entity_names(self) -> set[str]:
        return {e.name for e in self.entities}

    def validate(self) -> list[str]:
        """Return structural problems (empty means well-formed)."""
        problems: list[str] = []
        entity_list = [entity.name for entity in self.entities]
        duplicates = sorted({name for name in entity_list if entity_list.count(name) > 1})
        if duplicates:
            problems.append(f"duplicate entity names: {duplicates}")
        names = self.entity_names()
        for rel in self.relations:
            if rel.source not in names:
                problems.append(f"relation source {rel.source!r} is not an entity")
            if rel.target not in names:
                problems.append(f"relation target {rel.target!r} is not an entity")
        for a, b in self.causal_edges:
            if a not in names:
                problems.append(f"causal edge source {a!r} is not an entity")
            if b not in names:
                problems.append(f"causal edge target {b!r} is not an entity")
        qualitative_pairs: set[tuple[str, str]] = set()
        for relation in self.qualitative_relations:
            if relation.source not in names:
                problems.append(
                    f"qualitative source {relation.source!r} is not an entity")
            if relation.target not in names:
                problems.append(
                    f"qualitative target {relation.target!r} is not an entity")
            pair = (relation.source, relation.target)
            if pair in qualitative_pairs:
                problems.append(
                    f"duplicate qualitative relation {pair[0]!r} -> {pair[1]!r}")
            qualitative_pairs.add(pair)
            if (relation.sign in {"+", "-", "0"}
                    and pair not in set(self.causal_edges)):
                problems.append(
                    f"qualitative relation {pair[0]!r} -> {pair[1]!r} has no "
                    "matching causal edge")
        produced: set[str] = set()
        for law in self.laws:
            for out in law.outputs:
                if out in produced:
                    problems.append(f"output {out!r} produced by more than one law")
                produced.add(out)
        for law in self.laws:
            for inp in law.inputs:
                if inp not in names and inp not in produced:
                    problems.append(
                        f"law {law.name!r} input {inp!r} is neither an entity nor a law output")
            declared_inputs = set(law.inputs)
            declared_params = set(law.params)
            for output, expression in law.expressions.items():
                undeclared = sorted(expression.variables() - declared_inputs)
                if undeclared:
                    problems.append(
                        f"law {law.name!r} output {output!r} uses undeclared inputs {undeclared}")
                unbound = sorted(expression.parameters() - declared_params)
                if unbound:
                    problems.append(
                        f"law {law.name!r} output {output!r} uses unbound parameters {unbound}")
            used_params = set().union(*(expr.parameters() for expr in law.expressions.values()))
            unused_params = sorted(declared_params - used_params)
            if unused_params:
                problems.append(
                    f"law {law.name!r} declares unused parameters {unused_params}")
        if self.revision < 1:
            problems.append("revision must be at least 1")
        if self.status not in {"active", "invalidated", "superseded"}:
            problems.append(f"unknown mechanism status {self.status!r}")
        if self.abstraction_level < 0:
            problems.append("abstraction_level must be non-negative")
        if len(set(self.derived_from)) != len(self.derived_from):
            problems.append("derived_from contains duplicate mechanism ids")
        if self.id in self.derived_from:
            problems.append("a mechanism cannot derive from itself")
        if self.derived_from and self.abstraction_level < 1:
            problems.append(
                "a derived mechanism must have abstraction_level at least 1")
        known_units = set(names) | produced
        for law in self.laws:
            known_units |= set(law.params)
        for name in self.unit_map:
            if name not in known_units:
                problems.append(f"unit declared for unknown quantity {name!r}")
        invariant_ids: set[str] = set()
        for invariant in self.invariants:
            if invariant.id in invariant_ids:
                problems.append(f"duplicate invariant id {invariant.id!r}")
            invariant_ids.add(invariant.id)
            unknown = invariant.variables - known_units
            if unknown:
                problems.append(
                    f"invariant {invariant.id!r} references unknown variables "
                    f"{sorted(unknown)}")
        symmetry_ids: set[str] = set()
        for symmetry in self.symmetries:
            if symmetry.id in symmetry_ids:
                problems.append(f"duplicate symmetry id {symmetry.id!r}")
            symmetry_ids.add(symmetry.id)
            for name in (symmetry.left, symmetry.right):
                if name not in names:
                    problems.append(
                        f"symmetry {symmetry.id!r} references non-entity {name!r}")
        return problems

    def add_limitation(self, text: str, max_items: int = 200) -> None:
        """Append a unique limitation and keep the audit list bounded."""
        if max_items < 1:
            raise ValueError("max_items must be positive")
        if text and text not in self.limitations:
            self.limitations.append(text)
        if len(self.limitations) > max_items:
            del self.limitations[: len(self.limitations) - max_items]

    def add_counter_evidence(self, item: str, max_items: int = 200) -> None:
        """Append unique counter-evidence and keep the audit list bounded."""
        if max_items < 1:
            raise ValueError("max_items must be positive")
        if item and item not in self.counter_evidence:
            self.counter_evidence.append(item)
        if len(self.counter_evidence) > max_items:
            del self.counter_evidence[: len(self.counter_evidence) - max_items]

    def finite_on_validity_grid(self) -> tuple[bool, str]:
        """Check that every output is finite on the declared validity grid.

        ``design_points`` builds the grid from the mechanism's own range or
        positive conditions.  A mechanism that produces ``nan`` or ``inf`` at
        its declared boundary is not a valid mechanism, even if it fitted the
        interior training rows.
        """
        from .compression import design_points

        points = design_points(self)
        if not points:
            return False, (
                "no design point could be built from the validity conditions")
        for point in points:
            try:
                result = self.predict(point, strict=True)
            except (ValueError, KeyError, ZeroDivisionError,
                    FloatingPointError) as exc:
                return False, f"prediction failed at {point}: {exc}"
            for name, value in result.values.items():
                if not np.isfinite(value):
                    return False, f"{name} is not finite at {point}"
        return True, f"finite at {len(points)} design point(s)"

    def diff(self, other: "Mechanism") -> MechanismDiff:
        """Return a structured difference without mutating either mechanism."""
        left_entities = {entity.name for entity in self.entities}
        right_entities = {entity.name for entity in other.entities}
        left_laws = {law.name: law for law in self.laws}
        right_laws = {law.name: law for law in other.laws}
        left_edges = set(self.causal_edges)
        right_edges = set(other.causal_edges)
        left_conditions = {
            repr(condition.to_dict()) for condition in self.validity_conditions
        }
        right_conditions = {
            repr(condition.to_dict()) for condition in other.validity_conditions
        }
        left_predictions = {prediction.statement for prediction in self.predictions}
        right_predictions = {prediction.statement for prediction in other.predictions}
        parameter_changes: dict[str, tuple[float, float]] = {}
        for name in sorted(set(left_laws) & set(right_laws)):
            old_law = left_laws[name]
            new_law = right_laws[name]
            for parameter in sorted(set(old_law.params) & set(new_law.params)):
                old_mean = float(old_law.params[parameter].mean()[0])
                new_mean = float(new_law.params[parameter].mean()[0])
                old_std = float(old_law.params[parameter].std()[0])
                new_std = float(new_law.params[parameter].std()[0])
                if (abs(old_mean - new_mean) > 1e-12
                        or abs(old_std - new_std) > 1e-12):
                    parameter_changes[f"{name}.{parameter}"] = (
                        old_mean, new_mean)
        return MechanismDiff(
            left=self.id,
            right=other.id,
            added_entities=sorted(right_entities - left_entities),
            removed_entities=sorted(left_entities - right_entities),
            added_laws=sorted(set(right_laws) - set(left_laws)),
            removed_laws=sorted(set(left_laws) - set(right_laws)),
            changed_laws=sorted(
                name for name in set(left_laws) & set(right_laws)
                if left_laws[name].to_dict() != right_laws[name].to_dict()),
            added_causal_edges=sorted(right_edges - left_edges),
            removed_causal_edges=sorted(left_edges - right_edges),
            added_validity_conditions=sorted(right_conditions - left_conditions),
            removed_validity_conditions=sorted(left_conditions - right_conditions),
            added_predictions=sorted(right_predictions - left_predictions),
            removed_predictions=sorted(left_predictions - right_predictions),
            parameter_changes=parameter_changes,
        )

    def merge(self, other: "Mechanism", *, name: str | None = None,
              domain: str | None = None,
              description: str | None = None) -> "Mechanism":
        """Merge two active mechanisms, refusing every silent conflict.

        Laws with the same name must be identical, outputs may not be produced
        by two different laws, unit maps must agree, and entity/condition
        definitions may not contradict.  The result is validated and, when it
        declares units, dimensionally checked before it is returned.
        """
        if self.id == other.id:
            raise ValueError("merge requires two different mechanism ids")
        if self.status != "active" or other.status != "active":
            raise ValueError("only active mechanisms can be merged")
        entities: dict[str, Entity] = {}
        for entity in [*self.entities, *other.entities]:
            existing_entity = entities.get(entity.name)
            if (existing_entity is not None
                    and _entity_signature(existing_entity)
                    != _entity_signature(entity)):
                raise ValueError(
                    f"conflicting entity definitions for {entity.name!r}")
            entities.setdefault(entity.name, entity)
        relations: dict[tuple[str, str, str], Relation] = {}
        for relation in [*self.relations, *other.relations]:
            relation_key = (relation.source, relation.target, relation.kind)
            existing_relation = relations.get(relation_key)
            if (existing_relation is not None
                    and existing_relation != relation):
                raise ValueError(
                    f"conflicting relation {relation_key[0]!r} -> "
                    f"{relation_key[1]!r}")
            relations.setdefault(relation_key, relation)
        laws: dict[str, Law] = {}
        for law in [*self.laws, *other.laws]:
            existing_law = laws.get(law.name)
            if (existing_law is not None
                    and existing_law.to_dict() != law.to_dict()):
                raise ValueError(f"conflicting law definitions for {law.name!r}")
            laws.setdefault(law.name, law)
        outputs: dict[str, str] = {}
        for law in laws.values():
            for output in law.outputs:
                previous = outputs.get(output)
                if previous is not None and previous != law.name:
                    raise ValueError(
                        f"output {output!r} is produced by both "
                        f"{previous!r} and {law.name!r}")
                outputs[output] = law.name
        qualitative: dict[tuple[str, str], QualitativeRelation] = {}
        for qualitative_relation in [*self.qualitative_relations,
                                     *other.qualitative_relations]:
            qualitative_key = (qualitative_relation.source,
                               qualitative_relation.target)
            existing_qualitative = qualitative.get(qualitative_key)
            if (existing_qualitative is not None
                    and existing_qualitative.to_dict()
                    != qualitative_relation.to_dict()):
                raise ValueError(
                    f"conflicting qualitative relation "
                    f"{qualitative_key[0]!r} -> {qualitative_key[1]!r}")
            qualitative.setdefault(qualitative_key, qualitative_relation)
        conditions: dict[str, ValidityCondition] = {}
        for condition in [*self.validity_conditions,
                          *other.validity_conditions]:
            conditions.setdefault(repr(condition.to_dict()), condition)
        predictions: dict[str, Prediction] = {}
        for prediction in [*self.predictions, *other.predictions]:
            existing_prediction = predictions.get(prediction.statement)
            if (existing_prediction is not None
                    and existing_prediction.to_dict() != prediction.to_dict()):
                raise ValueError(
                    f"conflicting prediction {prediction.statement!r}")
            predictions.setdefault(prediction.statement, prediction)
        invariants: dict[str, Invariant] = {}
        for invariant in [*self.invariants, *other.invariants]:
            existing_invariant = invariants.get(invariant.id)
            if (existing_invariant is not None
                    and existing_invariant.to_dict() != invariant.to_dict()):
                raise ValueError(
                    f"conflicting invariant {invariant.id!r}")
            invariants.setdefault(invariant.id, invariant)
        symmetries: dict[str, Symmetry] = {}
        for symmetry in [*self.symmetries, *other.symmetries]:
            existing_symmetry = symmetries.get(symmetry.id)
            if (existing_symmetry is not None
                    and existing_symmetry.to_dict() != symmetry.to_dict()):
                raise ValueError(
                    f"conflicting symmetry {symmetry.id!r}")
            symmetries.setdefault(symmetry.id, symmetry)
        unit_map = dict(self.unit_map)
        for symbol, unit in other.unit_map.items():
            existing_unit = unit_map.get(symbol)
            if existing_unit is not None and existing_unit != unit:
                raise ValueError(
                    f"conflicting units for {symbol!r}: "
                    f"{existing_unit!r} vs {unit!r}")
            unit_map[symbol] = unit
        initial = dict(self.initial_conditions)
        for initial_key, initial_value in other.initial_conditions.items():
            if (initial_key in initial
                    and abs(initial[initial_key] - initial_value) > 1e-12):
                raise ValueError(
                    f"conflicting initial condition for {initial_key!r}")
            initial[initial_key] = initial_value
        boundary = dict(self.boundary_conditions)
        for boundary_key, boundary_value in other.boundary_conditions.items():
            if (boundary_key in boundary
                    and abs(boundary[boundary_key] - boundary_value) > 1e-12):
                raise ValueError(
                    f"conflicting boundary condition for {boundary_key!r}")
            boundary[boundary_key] = boundary_value
        merged_domain = domain or (
            self.domain if self.domain == other.domain
            else f"{self.domain}|{other.domain}")
        merged = Mechanism(
            id=f"{self.id}+{other.id}",
            name=name or f"{self.name} + {other.name}",
            domain=merged_domain,
            description=description or (
                f"merge of {self.name!r} and {other.name!r}"),
            entities=list(entities.values()),
            relations=list(relations.values()),
            laws=list(laws.values()),
            causal_edges=sorted(set(self.causal_edges) | set(other.causal_edges)),
            qualitative_relations=list(qualitative.values()),
            invariants=list(invariants.values()),
            symmetries=list(symmetries.values()),
            math_description=" and ".join(filter(None, [
                self.math_description, other.math_description])),
            initial_conditions=initial,
            boundary_conditions=boundary,
            validity_conditions=list(conditions.values()),
            predictions=list(predictions.values()),
            evidence_ids=sorted(set(self.evidence_ids) | set(other.evidence_ids)),
            limitations=list(dict.fromkeys(
                [*self.limitations, *other.limitations])),
            counter_evidence=list(dict.fromkeys(
                [*self.counter_evidence, *other.counter_evidence])),
            revision=1,
            status="active",
            unit_map=unit_map,
            abstraction_level=max(self.abstraction_level,
                                  other.abstraction_level),
            derived_from=sorted(set(self.derived_from) | set(other.derived_from)),
            residual_sd=max(self.residual_sd, other.residual_sd),
        )
        problems = merged.validate()
        if problems:
            raise ValueError(f"merged mechanism is malformed: {problems}")
        if merged.unit_map:
            from ..consistency.checker import check_mechanism_units

            report = check_mechanism_units([merged])
            if not report.is_consistent:
                raise ValueError(
                    "merged mechanism is dimensionally inconsistent: "
                    + "; ".join(finding.message for finding in report.findings))
        return merged

    def predict(self, inputs: dict[str, float], context: dict[str, Any] | None = None,
                strict: bool = False) -> PredictionResult:
        """Evaluate algebraic laws in dependency order, checking validity."""
        context = dict(context or {})
        available, order = self._run_laws(inputs)
        values = {k: v for k, v in available.items() if k not in inputs}
        check_ctx = {**inputs, **context, **values}
        violations = [c.description for c in self.validity_conditions
                      if not c.check(check_ctx)]
        if violations and strict:
            raise ValueError("mechanism used outside its validity conditions: " + "; ".join(violations))
        return PredictionResult(values=values, valid=not violations,
                                violations=violations, law_order=order)

    def _run_laws(
        self,
        inputs: dict[str, float],
        overrides: dict[tuple[str, str], float] | None = None,
    ) -> tuple[dict[str, float], list[str]]:
        """Evaluate algebraic laws in dependency order, with optional overrides.

        ``overrides`` maps ``(law_name, parameter_name)`` to a temporary value;
        this is used for finite-difference sensitivity without mutating the
        mechanism.
        """
        overrides = overrides or {}
        available: dict[str, float] = dict(inputs)
        pending = [law for law in self.laws if law.kind == "algebraic"]
        order: list[str] = []
        while pending:
            progressed = False
            for law in list(pending):
                if all(inp in available for inp in law.inputs):
                    params = law.param_means()
                    for (law_name, pname), value in overrides.items():
                        if law_name == law.name:
                            params[pname] = value
                    available.update(law.evaluate(available, params))
                    order.append(law.name)
                    pending.remove(law)
                    progressed = True
            if not progressed:
                missing = sorted({i for law in pending for i in law.inputs if i not in available})
                raise ValueError(f"cannot evaluate laws; unresolved inputs {missing}")
        return available, order

    def derive_predictions(self, design: list[dict[str, float]],
                           level: float = 0.95) -> list[Prediction]:
        """Turn point predictions into falsifiable interval predictions.

        Interval half-widths use first-order propagation of parameter standard
        deviations through finite differences.  This is a local approximation;
        callers that need exactness must say so in ``limitations``.
        """
        preds: list[Prediction] = []
        z = _z_for(level)
        for point in design:
            base = self.predict(point)
            interval: dict[str, tuple[float, float]] = {}
            for out, val in base.values.items():
                sd = self._output_sensitivity_sd(point, out)
                interval[out] = (val - z * sd, val + z * sd)
            preds.append(Prediction(statement=f"{self.name} at {point}", inputs=dict(point),
                                    expected=dict(base.values), interval=interval))
        return preds

    def _output_sensitivity_sd(self, point: dict[str, float], output: str) -> float:
        base = self.predict(point).values.get(output)
        if base is None:
            return 0.0
        var = 0.0
        for law in self.laws:
            for pname, dist in law.params.items():
                mu = float(np.atleast_1d(dist.mean())[0])
                sd = float(np.atleast_1d(dist.std())[0])
                if sd == 0.0:
                    continue
                step = max(abs(mu) * 1e-4, 1e-6)
                up, _ = self._run_laws(point, {(law.name, pname): mu + step})
                down, _ = self._run_laws(point, {(law.name, pname): mu - step})
                grad = (up[output] - down[output]) / (2 * step)
                var += (grad * sd) ** 2
        return float(np.sqrt(var))

    def complexity(self) -> int:
        """Description length: laws + parameters + relations + conditions."""
        return (sum(law.complexity() for law in self.laws) + len(self.relations)
                + len(self.validity_conditions) + len(self.entities))

    def parameter_distributions(self) -> dict[str, Distribution]:
        out: dict[str, Distribution] = {}
        for law in self.laws:
            for k, v in law.params.items():
                out[f"{law.name}.{k}"] = v
        return out

    def compressed(self, design: list[dict[str, float]] | None = None,
                   rtol: float = 1e-2,
                   atol: float = 1e-9) -> "CompressionResult":
        """Return a smaller mechanism if neutral parameters can be removed safely."""
        from .compression import compress_mechanism

        return compress_mechanism(self, design, rtol, atol)

    # -- abstraction levels --------------------------------------------------
    def algebraic_outputs(self) -> set[str]:
        return {output for law in self.laws if law.kind == "algebraic"
                for output in law.outputs}

    def external_inputs(self) -> list[str]:
        produced = self.algebraic_outputs()
        return sorted({name for law in self.laws if law.kind == "algebraic"
                       for name in law.inputs if name not in produced})

    def _input_condition(self, variable: str) -> ValidityCondition | None:
        for condition in self.validity_conditions:
            if condition.variable != variable:
                continue
            if condition.kind == "range":
                if condition.low is not None and condition.high is not None:
                    return condition
                continue
            if condition.kind == "positive":
                return condition
        return None

    def explain_from_deeper_principles(
        self,
        deeper: Iterable["Mechanism"],
        inputs: dict[str, float],
        context: dict[str, Any] | None = None,
        rtol: float = 1e-6,
    ) -> DeeperExplanation:
        """Try to derive this mechanism's prediction from deeper mechanisms.

        A candidate must be active, sit at a strictly lower abstraction level,
        produce every algebraic output of this mechanism and reproduce the
        prediction within ``rtol``.  When no candidate agrees, the best
        candidate and the formal reason are returned; nothing is installed.
        """
        if rtol < 0.0:
            raise ValueError("rtol must be non-negative")
        context = dict(context or {})
        produced = self.algebraic_outputs()
        if not produced:
            return DeeperExplanation(
                {}, [], float("inf"), False,
                "mechanism has no algebraic output to explain")
        base = self.predict(inputs, context, strict=True)
        missing = produced - set(base.values)
        if missing:
            return DeeperExplanation(
                {}, [], float("inf"), False,
                f"mechanism does not produce {sorted(missing)} for the given inputs")

        candidates: list[Mechanism] = []
        for candidate in deeper:
            if candidate.id == self.id or candidate.status != "active":
                continue
            if candidate.abstraction_level >= self.abstraction_level:
                continue
            if not produced <= candidate.algebraic_outputs():
                continue
            candidates.append(candidate)
        if not candidates:
            return DeeperExplanation(
                {}, [], float("inf"), False,
                f"no active mechanism below abstraction level "
                f"{self.abstraction_level} produces {sorted(produced)}")
        candidates.sort(key=lambda candidate: (
            0 if candidate.id in self.derived_from else 1,
            candidate.abstraction_level,
            candidate.id))

        reasons: list[str] = []
        best: tuple[float, Mechanism, dict[str, float]] | None = None
        for candidate in candidates:
            try:
                result = candidate.predict(inputs, context)
            except ValueError as exc:
                reasons.append(f"{candidate.id}: {exc}")
                continue
            if not result.valid:
                reasons.append(
                    f"{candidate.id}: prediction is outside its validity conditions")
                continue
            if not produced <= set(result.values):
                reasons.append(
                    f"{candidate.id}: does not produce "
                    f"{sorted(produced - set(result.values))}")
                continue
            values = {output: float(result.values[output]) for output in sorted(produced)}
            agreement = 0.0
            for output, value in values.items():
                nominal = float(base.values[output])
                agreement = max(
                    agreement,
                    abs(nominal - value) / max(abs(nominal), abs(value), 1e-12))
            if agreement <= rtol:
                return DeeperExplanation(
                    values, [candidate.id], agreement, True,
                    f"explained by {candidate.id} within rtol {rtol:g}",
                    sorted(produced))
            reasons.append(
                f"{candidate.id}: agreement {agreement:.3g} exceeds rtol {rtol:g}")
            if best is None or agreement < best[0]:
                best = (agreement, candidate, values)
        if best is not None:
            agreement, candidate, values = best
            return DeeperExplanation(
                values, [candidate.id], agreement, False, "; ".join(reasons),
                sorted(produced))
        return DeeperExplanation(
            {}, [], float("inf"), False,
            "; ".join(reasons) or "no deeper candidate could be evaluated",
            sorted(produced))

    def _nominal_design(self) -> tuple[dict[str, float],
                                       dict[str, tuple[float, float]], list[str]]:
        nominal: dict[str, float] = {}
        spans: dict[str, tuple[float, float]] = {}
        notes: list[str] = []
        for name in self.external_inputs():
            condition = self._input_condition(name)
            if condition is None:
                notes.append(
                    f"input {name!r} has no range or positive validity condition; "
                    "its probes are not generated")
                continue
            if condition.kind == "range":
                low = float(condition.low)  # type: ignore[arg-type]
                high = float(condition.high)  # type: ignore[arg-type]
                if high <= low:
                    notes.append(
                        f"input {name!r} has an empty validity range "
                        f"[{low:g}, {high:g}]; its probes are not generated")
                    continue
                nominal[name] = 0.5 * (low + high)
                spans[name] = (low, high)
            else:
                nominal[name] = 1.0
                spans[name] = (0.5, 2.0)
        return nominal, spans, notes

    def generate_falsifying_conditions(
        self,
        context: dict[str, Any] | None = None,
        parameter_tolerance: float = 0.1,
        edge_tolerance: float = 1e-9,
    ) -> FalsifyingPlan:
        """Generate executable probes where the mechanism should break.

        Three families are produced from declared structure, never from
        assumption: boundary probes outside every range/positive/context
        condition, parameter probes at the edge of each parameter's two-sigma
        interval, and causal-edge probes that perturb a parent and check that
        the child actually responds.  Conditions that cannot be placed from
        the declared validity region are reported in ``notes`` instead.
        """
        if parameter_tolerance < 0.0 or edge_tolerance < 0.0:
            raise ValueError("tolerances must be non-negative")
        context = dict(context or {})
        nominal, spans, notes = self._nominal_design()
        conditions: list[FalsifyingCondition] = []

        for name in self.external_inputs():
            condition = self._input_condition(name)
            if condition is None:
                continue
            if condition.kind == "range":
                low = float(condition.low)  # type: ignore[arg-type]
                high = float(condition.high)  # type: ignore[arg-type]
                span = high - low
                probes = [
                    (low - 0.05 * span, "below the lower bound"),
                    (high + 0.05 * span, "above the upper bound"),
                ]
                for value, where in probes:
                    point = dict(nominal)
                    point[name] = float(value)
                    conditions.append(FalsifyingCondition(
                        kind="outside_validity",
                        description=f"{name}={value:g} ({where})",
                        inputs=point,
                        context=dict(context),
                        expectation=(
                            "a strict prediction must refuse a point outside the "
                            "declared validity region"),
                    ))
                for value, where in ((low, "lower bound"), (high, "upper bound")):
                    point = dict(nominal)
                    point[name] = float(value)
                    conditions.append(FalsifyingCondition(
                        kind="boundary",
                        description=f"{name}={value:g} (at the {where})",
                        inputs=point,
                        context=dict(context),
                        expectation=(
                            "a prediction at the declared boundary must be "
                            "defined and finite"),
                    ))
            else:
                probes = [(0.0, "at zero"), (-1.0, "at a negative value")]
                for value, where in probes:
                    point = dict(nominal)
                    point[name] = float(value)
                    conditions.append(FalsifyingCondition(
                        kind="outside_validity",
                        description=f"{name}={value:g} ({where})",
                        inputs=point,
                        context=dict(context),
                        expectation=(
                            "a strict prediction must refuse a point outside the "
                            "declared validity region"),
                    ))

        for condition in self.validity_conditions:
            if condition.kind not in {"context_equals", "context_in"}:
                continue
            alternative = _alternative_context(condition)
            if alternative is None:
                notes.append(
                    f"context condition {condition.description!r} has no "
                    "constructible alternative; no probe generated")
                continue
            alternative_context = dict(context)
            alternative_context[condition.context_key or ""] = alternative
            conditions.append(FalsifyingCondition(
                kind="outside_validity",
                description=(
                    f"context {condition.context_key}="
                    f"{alternative!r} instead of {condition.context_value!r}"),
                inputs=dict(nominal),
                context=alternative_context,
                expectation=(
                    "a strict prediction must refuse a context outside the "
                    "declared validity region"),
            ))

        missing_nominal = sorted(set(self.external_inputs()) - set(nominal))
        if missing_nominal:
            notes.append(
                f"parameter and causal probes skipped: no nominal point for "
                f"{missing_nominal}")
        else:
            for law in self.laws:
                if law.kind != "algebraic":
                    continue
                for name, distribution in law.params.items():
                    mean = float(np.atleast_1d(distribution.mean())[0])
                    sd = float(np.atleast_1d(distribution.std())[0])
                    if sd <= 0.0:
                        continue
                    for output in law.outputs:
                        if name not in law.expressions[output].parameters():
                            continue
                        for sign, label in ((1.0, "upper"), (-1.0, "lower")):
                            value = mean + sign * 2.0 * sd
                            if value == mean:
                                continue
                            conditions.append(FalsifyingCondition(
                                kind="parameter_instability",
                                description=(
                                    f"parameter {law.name}.{name} at its 2-sigma "
                                    f"{label} value {value:g}"),
                                inputs=dict(nominal),
                                context=dict(context),
                                overrides={(law.name, name): float(value)},
                                output=output,
                                tolerance=parameter_tolerance,
                                expectation=(
                                    "a point prediction must stay stable within "
                                    "the declared parameter tolerance"),
                            ))
            produced = self.algebraic_outputs()
            for source, target in self.causal_edges:
                if source not in nominal:
                    notes.append(
                        f"causal edge {source}->{target} not probed: "
                        "source is not an external input")
                    continue
                if target not in produced:
                    notes.append(
                        f"causal edge {source}->{target} not probed: "
                        "target is not produced by an algebraic law")
                    continue
                if source in spans:
                    low, high = spans[source]
                    delta = 0.1 * (high - low)
                else:
                    delta = max(0.1 * abs(nominal[source]), 1e-6)
                if delta == 0.0:
                    notes.append(
                        f"causal edge {source}->{target} not probed: zero step")
                    continue
                conditions.append(FalsifyingCondition(
                    kind="inactive_causal_edge",
                    description=f"perturb {source} by {delta:g} and observe {target}",
                    inputs=dict(nominal),
                    context=dict(context),
                    source=source,
                    target=target,
                    delta=float(delta),
                    tolerance=edge_tolerance,
                    expectation=(
                        "a declared causal edge must change its target when "
                        "the source is perturbed"),
                ))
            for relation in self.qualitative_relations:
                if relation.sign not in {"+", "-", "0"}:
                    continue
                if relation.source not in nominal:
                    notes.append(
                        f"qualitative relation {relation.source}->{relation.target} "
                        "not probed: source is not an external input")
                    continue
                if relation.target not in produced:
                    notes.append(
                        f"qualitative relation {relation.source}->{relation.target} "
                        "not probed: target is not produced by an algebraic law")
                    continue
                if relation.source in spans:
                    low, high = spans[relation.source]
                    delta = 0.1 * (high - low)
                else:
                    delta = max(0.1 * abs(nominal[relation.source]), 1e-6)
                if delta == 0.0:
                    continue
                conditions.append(FalsifyingCondition(
                    kind="qualitative_violation",
                    description=(
                        f"perturb {relation.source} by {delta:g} and check "
                        f"sign {relation.sign!r} of {relation.target}"),
                    inputs=dict(nominal),
                    context=dict(context),
                    source=relation.source,
                    target=relation.target,
                    sign=relation.sign,
                    delta=float(delta),
                    tolerance=edge_tolerance,
                    expectation=(
                        "a declared qualitative sign must hold when the source "
                        "is perturbed"),
                ))

        if not conditions:
            notes.append(
                "no executable falsifying condition could be generated from "
                "the declared structure")
        return FalsifyingPlan(conditions, notes)

    def causal_parents(self, node: str) -> list[str]:
        return [a for a, b in self.causal_edges if b == node]

    def causal_children(self, node: str) -> list[str]:
        return [b for a, b in self.causal_edges if a == node]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "name": self.name, "domain": self.domain,
            "description": self.description,
            "entities": [{"name": e.name,
                          "properties": {p.name: {"unit": p.unit,
                                                  "distribution": _dist_to_dict(p.distribution)}
                                         for p in e.properties.values()}}
                         for e in self.entities],
            "relations": [{"source": r.source, "target": r.target, "kind": r.kind,
                           "params": r.params} for r in self.relations],
            "laws": [law.to_dict() for law in self.laws],
            "causal_edges": [list(e) for e in self.causal_edges],
            "qualitative_relations": [relation.to_dict()
                                      for relation in self.qualitative_relations],
            "invariants": [invariant.to_dict() for invariant in self.invariants],
            "symmetries": [symmetry.to_dict() for symmetry in self.symmetries],
            "math_description": self.math_description,
            "initial_conditions": dict(self.initial_conditions),
            "boundary_conditions": dict(self.boundary_conditions),
            "validity_conditions": [c.to_dict() for c in self.validity_conditions],
            "predictions": [p.to_dict() for p in self.predictions],
            "evidence_ids": list(self.evidence_ids),
            "limitations": list(self.limitations),
            "counter_evidence": list(self.counter_evidence),
            "revision": self.revision,
            "status": self.status,
            "supersedes": self.supersedes,
            "invalidated_by": self.invalidated_by,
            "unit_map": dict(self.unit_map),
            "abstraction_level": self.abstraction_level,
            "derived_from": list(self.derived_from),
            "residual_sd": self.residual_sd,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Mechanism":
        return Mechanism(
            id=d["id"], name=d["name"], domain=d["domain"],
            description=d.get("description", ""),
            entities=[Entity(name=e["name"],
                             properties={k: Property(k, v.get("unit", ""),
                                                     _dist_from_dict(v.get("distribution")))
                                         for k, v in e.get("properties", {}).items()})
                      for e in d.get("entities", [])],
            relations=[Relation(**r) for r in d.get("relations", [])],
            laws=[Law.from_dict(l) for l in d.get("laws", [])],
            causal_edges=[tuple(e) for e in d.get("causal_edges", [])],
            qualitative_relations=[
                QualitativeRelation.from_dict(relation)
                for relation in d.get("qualitative_relations", [])],
            invariants=[Invariant.from_dict(item)
                        for item in d.get("invariants", [])],
            symmetries=[Symmetry.from_dict(item)
                        for item in d.get("symmetries", [])],
            math_description=d.get("math_description", ""),
            initial_conditions=dict(d.get("initial_conditions", {})),
            boundary_conditions=dict(d.get("boundary_conditions", {})),
            validity_conditions=[ValidityCondition.from_dict(c)
                                 for c in d.get("validity_conditions", [])],
            predictions=[Prediction.from_dict(p) for p in d.get("predictions", [])],
            evidence_ids=list(d.get("evidence_ids", [])),
            limitations=list(d.get("limitations", [])),
            counter_evidence=list(d.get("counter_evidence", [])),
            revision=int(d.get("revision", 1)),
            status=str(d.get("status", "active")),
            supersedes=d.get("supersedes"),
            invalidated_by=d.get("invalidated_by"),
            unit_map=dict(d.get("unit_map", {})),
            abstraction_level=int(d.get("abstraction_level", 0)),
            derived_from=list(d.get("derived_from", [])),
            residual_sd=float(d.get("residual_sd", 0.0)),
        )


def _alternative_context(condition: ValidityCondition) -> Any:
    """Construct a concrete context value outside a declared context condition."""
    value = condition.context_value
    if condition.kind == "context_equals":
        if isinstance(value, bool):
            return not value
        if isinstance(value, (int, float)):
            return value + 1
        if isinstance(value, str):
            return value + "__outside"
        return None
    if condition.kind == "context_in":
        if not isinstance(value, (list, tuple, set, frozenset)) or not value:
            return None
        values = list(value)
        if all(isinstance(item, bool) for item in values):
            return not values[0]
        if all(isinstance(item, (int, float)) for item in values):
            return max(float(item) for item in values) + 1.0
        if all(isinstance(item, str) for item in values):
            return values[0] + "__outside"
        return None
    return None


def _z_for(level: float) -> float:
    from scipy.stats import norm
    return float(norm.ppf(0.5 + level / 2.0))
