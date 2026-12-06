"""The mechanism network: composition, dependency and cross-domain analogy.

Isolated mechanisms are not understanding.  NIA must be able to compose
mechanisms into larger models, trace which sub-mechanisms a conclusion
depends on, and recognise when two mechanisms share a deeper principle rather
than a superficial resemblance.  This module implements those operations on
an explicit graph; no operation silently drops a mechanism or an edge.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
from dataclasses import dataclass, field, replace as dataclass_replace
from itertools import combinations
from typing import TYPE_CHECKING, Any

from ..expression import Binary, Const, Expr, Param, Unary, Var, substitute
from ..serialization import dist_to_dict
from ..uncertainty import Distribution, Gaussian
from .mechanism import (
    DeeperExplanation, Entity, Law, Mechanism, QualitativeRelation,
    Relation, ValidityCondition,
)
from .invariants import Invariant, Symmetry

if TYPE_CHECKING:
    from .compression import CompressionResult
    from .unification import SharedPrinciple


def _entity_signature(entity: Entity) -> dict[str, Any]:
    """Canonical, value-based signature used to compare entities across parts.

    Dataclass equality compares ``Distribution`` objects by identity, so two
    independently constructed but identical properties would be misclassified
    as a conflict.  The serialised form compares values instead.
    """
    return {
        "name": entity.name,
        "properties": {
            name: {"unit": prop.unit, "distribution": dist_to_dict(prop.distribution)}
            for name, prop in entity.properties.items()
        },
    }


def _expression_shape(expr: Expr) -> str:
    """Canonical shape with variable and parameter names abstracted away."""
    if isinstance(expr, Const):
        return "const"
    if isinstance(expr, Var):
        return "var"
    if isinstance(expr, Param):
        return "param"
    if isinstance(expr, Unary):
        return f"{expr.op}({_expression_shape(expr.arg)})"
    if isinstance(expr, Binary):
        return f"({_expression_shape(expr.left)} {expr.op} {_expression_shape(expr.right)})"
    return type(expr).__name__


@dataclass
class SharedStructure:
    """Result of comparing two mechanisms for a common underlying structure."""

    common_law_forms: set[str] = field(default_factory=set)
    common_motif_kinds: dict[str, int] = field(default_factory=dict)
    common_expression_shapes: set[str] = field(default_factory=set)
    common_dimensionless_signatures: set[tuple[Any, ...]] = field(default_factory=set)
    common_qualitative_behaviors: set[str] = field(default_factory=set)
    qualitative_measured: bool = False
    score: float = 0.0
    explanation: str = ""


def qualitative_behaviors(mechanism: Mechanism) -> set[str]:
    """Classify monotone behaviour per law form from the declared validity box.

    A signature is only produced when every input of an algebraic law has an
    explicit range or positive condition; otherwise the behaviour is
    unmeasured rather than guessed.
    """
    signatures: set[str] = set()
    for law in mechanism.laws:
        if law.kind != "algebraic" or not law.inputs:
            continue
        nominal: dict[str, float] = {}
        axes: dict[str, list[float]] = {}
        measured = True
        for name in law.inputs:
            condition = next((condition for condition in mechanism.validity_conditions
                              if condition.variable == name), None)
            if condition is None:
                measured = False
                break
            if (condition.kind == "range"
                    and condition.low is not None and condition.high is not None):
                low = float(condition.low)
                high = float(condition.high)
                if high <= low:
                    measured = False
                    break
                nominal[name] = 0.5 * (low + high)
                axes[name] = [low, 0.5 * (low + high), high]
            elif condition.kind == "positive":
                nominal[name] = 1.0
                axes[name] = [0.5, 1.0, 2.0]
            else:
                measured = False
                break
        if not measured:
            continue
        for output in law.outputs:
            behaviors: list[str] = []
            for name in law.inputs:
                values: list[float] = []
                failed = False
                for value in axes[name]:
                    environment = dict(nominal)
                    environment[name] = value
                    try:
                        values.append(float(law.evaluate(environment)[output]))
                    except (ValueError, ZeroDivisionError, OverflowError):
                        failed = True
                        break
                if failed or not _all_finite(values):
                    failed = True
                if failed:
                    behaviors = []
                    break
                diffs = [right - left for left, right in zip(values, values[1:])]
                tolerance = 1e-12 * max(1.0, max(abs(value) for value in values))
                if all(diff > tolerance for diff in diffs):
                    behaviors.append("increasing")
                elif all(diff < -tolerance for diff in diffs):
                    behaviors.append("decreasing")
                elif all(abs(diff) <= tolerance for diff in diffs):
                    behaviors.append("constant")
                else:
                    behaviors.append("nonmonotone")
            if not behaviors:
                continue
            counts = Counter(behaviors)
            signature = "|".join(
                f"{law.form}:{behavior}={counts[behavior]}"
                for behavior in sorted(counts))
            signatures.add(signature)
    return signatures


def _all_finite(values: list[float]) -> bool:
    return all(value == value and abs(value) != float("inf") for value in values)


@dataclass
class MechanismHierarchy:
    """Explicit multi-level view of the active mechanism network."""

    levels: dict[int, list[str]]
    parents: dict[str, list[str]]
    children: dict[str, list[str]]
    roots: list[str]
    leaves: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "levels": {str(level): list(ids) for level, ids in sorted(self.levels.items())},
            "parents": {key: list(value) for key, value in self.parents.items()},
            "children": {key: list(value) for key, value in self.children.items()},
            "roots": list(self.roots),
            "leaves": list(self.leaves),
        }


@dataclass(frozen=True)
class LevelInconsistency:
    child_id: str
    parent_id: str
    output: str
    child_value: float
    parent_value: float
    relative_error: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "child_id": self.child_id,
            "parent_id": self.parent_id,
            "output": self.output,
            "child_value": self.child_value,
            "parent_value": self.parent_value,
            "relative_error": self.relative_error,
        }


@dataclass
class LevelConsistencyReport:
    inconsistencies: list[LevelInconsistency] = field(default_factory=list)
    checked_points: int = 0
    checked_outputs: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def is_consistent(self) -> bool:
        return not self.inconsistencies

    def to_dict(self) -> dict[str, Any]:
        return {
            "consistent": self.is_consistent,
            "checked_points": self.checked_points,
            "checked_outputs": self.checked_outputs,
            "inconsistencies": [item.to_dict() for item in self.inconsistencies],
            "notes": list(self.notes),
        }


@dataclass
class UnderstandingCompressionResult:
    original: Mechanism
    mechanism: Mechanism
    accepted: bool
    steps: list[dict[str, Any]] = field(default_factory=list)
    removed_parameters: list[str] = field(default_factory=list)
    removed_conditions: list[str] = field(default_factory=list)
    removed_entities: list[str] = field(default_factory=list)
    max_relative_error: float | None = None
    design_points: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "mechanism_id": self.mechanism.id,
            "original_complexity": self.original.complexity(),
            "compressed_complexity": self.mechanism.complexity(),
            "steps": list(self.steps),
            "removed_parameters": list(self.removed_parameters),
            "removed_conditions": list(self.removed_conditions),
            "removed_entities": list(self.removed_entities),
            "max_relative_error": self.max_relative_error,
            "design_points": self.design_points,
            "notes": list(self.notes),
        }


def condition_implies(stricter: ValidityCondition,
                      looser: ValidityCondition) -> bool:
    """True when every point accepted by ``stricter`` is accepted by ``looser``."""
    if stricter == looser:
        return True
    if stricter.variable is not None and stricter.variable == looser.variable:
        if stricter.kind == "range" and looser.kind == "range":
            stricter_low = -math.inf if stricter.low is None else float(stricter.low)
            stricter_high = math.inf if stricter.high is None else float(stricter.high)
            looser_low = -math.inf if looser.low is None else float(looser.low)
            looser_high = math.inf if looser.high is None else float(looser.high)
            return stricter_low >= looser_low and stricter_high <= looser_high
        if stricter.kind == "range" and looser.kind == "positive":
            return stricter.low is not None and float(stricter.low) > 0.0
        return False
    if stricter.kind == "context_equals" and looser.kind == "context_equals":
        return (stricter.context_key == looser.context_key
                and stricter.context_value == looser.context_value)
    if stricter.kind == "context_equals" and looser.kind == "context_in":
        values = looser.context_value
        if not isinstance(values, (list, tuple, set, frozenset)):
            return False
        return (stricter.context_key == looser.context_key
                and stricter.context_value in values)
    if stricter.kind == "context_in" and looser.kind == "context_in":
        stricter_values = stricter.context_value
        looser_values = looser.context_value
        if not isinstance(stricter_values, (list, tuple, set, frozenset)):
            return False
        if not isinstance(looser_values, (list, tuple, set, frozenset)):
            return False
        return (stricter.context_key == looser.context_key
                and set(stricter_values) <= set(looser_values))
    return False


def redundant_condition_indices(
        conditions: list[ValidityCondition]) -> list[int]:
    """Indices of conditions implied by another condition in the same list."""
    redundant: list[int] = []
    for index, looser in enumerate(conditions):
        for other_index, stricter in enumerate(conditions):
            if index == other_index:
                continue
            if not condition_implies(stricter, looser):
                continue
            if stricter == looser and other_index > index:
                continue
            redundant.append(index)
            break
    return redundant


def _mark_compressed(description: str) -> str:
    if "[compressed]" in description:
        return description
    return f"{description} [compressed]"


def unused_entity_names(mechanism: Mechanism) -> list[str]:
    """Entities that no law, edge, relation, condition or unit map references."""
    used: set[str] = set()
    for law in mechanism.laws:
        used |= set(law.inputs) | set(law.outputs) | set(law.params)
    for source, target in mechanism.causal_edges:
        used |= {source, target}
    for relation in mechanism.relations:
        used |= {relation.source, relation.target}
    for condition in mechanism.validity_conditions:
        if condition.variable is not None:
            used.add(condition.variable)
    used |= set(mechanism.initial_conditions)
    used |= set(mechanism.boundary_conditions)
    used |= set(mechanism.unit_map)
    return [entity.name for entity in mechanism.entities if entity.name not in used]


class MechanismNetwork:
    def __init__(self) -> None:
        self._mechanisms: dict[str, Mechanism] = {}
        self._composition: list[tuple[str, str]] = []  # (part_id, composite_id)
        self._history: dict[str, list[Mechanism]] = {}
        self._principles: dict[str, SharedPrinciple] = {}

    # -- basic graph ---------------------------------------------------------
    def add(self, mechanism: Mechanism, validate: bool = True) -> None:
        if mechanism.id in self._mechanisms:
            raise ValueError(f"mechanism {mechanism.id!r} already present")
        if mechanism.status != "active":
            raise ValueError(f"only active mechanisms can be added; {mechanism.id!r} is {mechanism.status!r}")
        if validate:
            problems = mechanism.validate()
            if problems:
                raise ValueError(f"invalid mechanism {mechanism.id!r}: {problems}")
            if mechanism.unit_map:
                from ..consistency.checker import check_mechanism_units

                unit_report = check_mechanism_units([mechanism])
                if not unit_report.is_consistent:
                    raise ValueError(
                        f"invalid mechanism {mechanism.id!r}: unit consistency failed: "
                        f"{[finding.message for finding in unit_report.findings]}")
        self._mechanisms[mechanism.id] = mechanism

    def remove(self, mechanism_id: str) -> Mechanism:
        if mechanism_id not in self._mechanisms:
            raise KeyError(mechanism_id)
        mechanism = self._mechanisms.pop(mechanism_id)
        self._history.setdefault(mechanism_id, []).append(mechanism)
        self._composition = [(a, b) for a, b in self._composition if mechanism_id not in (a, b)]
        return mechanism

    def get(self, mechanism_id: str) -> Mechanism:
        return self._mechanisms[mechanism_id]

    def __contains__(self, mechanism_id: str) -> bool:
        return mechanism_id in self._mechanisms

    def __len__(self) -> int:
        return len(self._mechanisms)

    def ids(self) -> list[str]:
        return list(self._mechanisms)

    def all(self) -> list[Mechanism]:
        return list(self._mechanisms.values())

    def active(self) -> list[Mechanism]:
        return [m for m in self._mechanisms.values() if m.status == "active"]

    def by_domain(self, domain: str) -> list[Mechanism]:
        return [m for m in self._mechanisms.values() if m.domain == domain]

    def merge_mechanisms(self, first_id: str, second_id: str, *,
                         name: str | None = None,
                         domain: str | None = None) -> Mechanism:
        """Merge two connected mechanisms and install the result."""
        first = self.get(first_id)
        second = self.get(second_id)
        merged = first.merge(second, name=name, domain=domain)
        self.add(merged)
        return merged

    # -- composition ---------------------------------------------------------
    def compose(
        self,
        new_id: str,
        new_name: str,
        part_ids: list[str],
        description: str = "",
    ) -> Mechanism:
        """Compose existing mechanisms into a larger one.

        Duplicate law outputs are rejected rather than silently overwritten:
        two sub-mechanisms that both claim to produce the same quantity must be
        reconciled first, otherwise composition would create a hidden
        inconsistency.
        """
        if not part_ids:
            raise ValueError("composition needs at least one part")
        if len(set(part_ids)) != len(part_ids):
            raise ValueError("composition part list contains duplicates")
        parts = [self.get(p) for p in part_ids]
        outputs: set[str] = set()
        entities: dict[str, Entity] = {}
        entity_signatures: dict[str, dict[str, Any]] = {}
        relations: list[Relation] = []
        laws = []
        edges: list[tuple[str, str]] = []
        qualitative_relations: list[QualitativeRelation] = []
        qualitative_signs: dict[tuple[str, str], str] = {}
        invariants: list[Invariant] = []
        symmetries: list[Symmetry] = []
        conditions: list[ValidityCondition] = []
        evidence: list[str] = []
        limitations: list[str] = []
        counter_evidence: list[str] = []
        predictions = []
        initial_conditions: dict[str, float] = {}
        boundary_conditions: dict[str, float] = {}
        unit_map: dict[str, str] = {}
        math_parts: list[str] = []
        part_descriptions: list[str] = []

        def merge_conditioned(target: dict[str, float], source: dict[str, float],
                              label: str) -> None:
            for key, value in source.items():
                if key in target and target[key] != value:
                    raise ValueError(
                        f"conflicting {label} for {key!r}: {target[key]!r} vs {value!r}")
                target[key] = value

        for part in parts:
            for law in part.laws:
                overlap = outputs & set(law.outputs)
                if overlap:
                    raise ValueError(
                        f"composed mechanisms both produce {sorted(overlap)}; reconcile first"
                    )
                outputs |= set(law.outputs)
                laws.append(law)
            for ent in part.entities:
                signature = _entity_signature(ent)
                if ent.name in entity_signatures and entity_signatures[ent.name] != signature:
                    raise ValueError(f"entity {ent.name!r} defined inconsistently across parts")
                entity_signatures[ent.name] = signature
                entities[ent.name] = ent
            relations.extend(r for r in part.relations if r not in relations)
            for e in part.causal_edges:
                if e not in edges:
                    edges.append(e)
            for relation in part.qualitative_relations:
                pair = (relation.source, relation.target)
                if pair in qualitative_signs:
                    if qualitative_signs[pair] != relation.sign:
                        raise ValueError(
                            f"conflicting qualitative signs for {pair[0]!r} -> "
                            f"{pair[1]!r}: {qualitative_signs[pair]!r} vs "
                            f"{relation.sign!r}")
                    continue
                qualitative_signs[pair] = relation.sign
                qualitative_relations.append(relation)
            for invariant in part.invariants:
                if invariant not in invariants:
                    invariants.append(invariant)
            for symmetry in part.symmetries:
                if symmetry not in symmetries:
                    symmetries.append(symmetry)
            for condition in part.validity_conditions:
                if condition not in conditions:
                    conditions.append(condition)
            evidence.extend(part.evidence_ids)
            limitations.extend(part.limitations)
            counter_evidence.extend(part.counter_evidence)
            for prediction in part.predictions:
                if prediction not in predictions:
                    predictions.append(prediction)
            merge_conditioned(initial_conditions, part.initial_conditions, "initial condition")
            merge_conditioned(boundary_conditions, part.boundary_conditions, "boundary condition")
            for name, unit in part.unit_map.items():
                if name in unit_map and unit_map[name] != unit:
                    raise ValueError(
                        f"conflicting units for {name!r}: {unit_map[name]!r} vs {unit!r}")
                unit_map[name] = unit
            if part.math_description and part.math_description not in math_parts:
                math_parts.append(part.math_description)
            if part.description and part.description not in part_descriptions:
                part_descriptions.append(part.description)

        composite = Mechanism(
            id=new_id,
            name=new_name,
            domain="composite",
            description=description or "; ".join(part_descriptions),
            entities=list(entities.values()),
            relations=relations,
            laws=laws,
            causal_edges=edges,
            qualitative_relations=qualitative_relations,
            invariants=invariants,
            symmetries=symmetries,
            math_description=" ; ".join(math_parts),
            initial_conditions=initial_conditions,
            boundary_conditions=boundary_conditions,
            validity_conditions=conditions,
            predictions=predictions,
            evidence_ids=sorted(set(evidence)),
            limitations=sorted(set(limitations)),
            counter_evidence=sorted(set(counter_evidence)),
            unit_map=unit_map,
            abstraction_level=max((part.abstraction_level for part in parts), default=0) + 1,
            derived_from=sorted(part_ids),
            residual_sd=max((self.get(part_id).residual_sd
                             for part_id in part_ids), default=0.0),
        )
        self.add(composite)
        for p in part_ids:
            self._composition.append((p, new_id))
        return composite

    def parts_of(self, mechanism_id: str) -> list[str]:
        return [a for a, b in self._composition if b == mechanism_id]

    def dependency_closure(self, mechanism_id: str) -> set[str]:
        """All mechanisms a given mechanism transitively depends on (incl. itself)."""
        seen: set[str] = set()
        stack = [mechanism_id]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(self.parts_of(cur))
        return seen

    def hierarchy(self) -> dict[str, list[str]]:
        """Composite mechanisms mapped to their direct parts."""
        return {composite: self.parts_of(composite)
                for composite in self._mechanisms if self.parts_of(composite)}

    # -- multi-level hierarchy -----------------------------------------------
    def build_hierarchy(self) -> MechanismHierarchy:
        """Build and validate the explicit abstraction hierarchy.

        Parent links come only from declared ``derived_from`` ids and
        composition edges.  An unknown parent, a cycle or a child that is not
        strictly above its parent raises instead of producing a silent gap.
        """
        active = self.active()
        ids = {mechanism.id for mechanism in active}
        parents: dict[str, list[str]] = {}
        for mechanism in active:
            links = list(dict.fromkeys([*mechanism.derived_from,
                                        *self.parts_of(mechanism.id)]))
            for parent in links:
                if parent not in ids:
                    raise ValueError(
                        f"mechanism {mechanism.id!r} derives from unknown or "
                        f"inactive mechanism {parent!r}")
            parents[mechanism.id] = links
        state: dict[str, int] = {}

        def visit(node: str, stack: list[str]) -> None:
            if state.get(node) == 1:
                cycle = " -> ".join([*stack, node])
                raise ValueError(f"abstraction hierarchy contains a cycle: {cycle}")
            if state.get(node) == 2:
                return
            state[node] = 1
            for parent in parents[node]:
                parent_level = self.get(parent).abstraction_level
                child_level = self.get(node).abstraction_level
                if parent_level >= child_level:
                    raise ValueError(
                        f"hierarchy level inconsistency: {node!r} at level "
                        f"{child_level} does not sit above parent {parent!r} "
                        f"at level {parent_level}")
                visit(parent, [*stack, node])
            state[node] = 2

        for mechanism_id in sorted(ids):
            visit(mechanism_id, [])
        children: dict[str, list[str]] = {mechanism_id: [] for mechanism_id in ids}
        for child, parent_ids in parents.items():
            for parent in parent_ids:
                children[parent].append(child)
        levels: dict[int, list[str]] = {}
        for mechanism in active:
            levels.setdefault(mechanism.abstraction_level, []).append(mechanism.id)
        for level in levels:
            levels[level].sort()
        roots = sorted(mechanism_id for mechanism_id in ids if not parents[mechanism_id])
        leaves = sorted(mechanism_id for mechanism_id in ids if not children[mechanism_id])
        return MechanismHierarchy(
            levels=levels,
            parents={key: list(value) for key, value in parents.items()},
            children={key: sorted(value) for key, value in children.items()},
            roots=roots,
            leaves=leaves,
        )

    def detect_inconsistencies_across_levels(
        self,
        design: list[dict[str, float]] | None = None,
        rtol: float = 1e-3,
    ) -> LevelConsistencyReport:
        """Check that every parent reproduces its child's predictions.

        The comparison uses a design grid from the child's validity
        conditions.  A missing validity region is reported as a note, never
        treated as agreement.
        """
        if rtol < 0.0:
            raise ValueError("rtol must be non-negative")
        from .compression import design_points

        hierarchy = self.build_hierarchy()
        report = LevelConsistencyReport()
        for child_id, parent_ids in hierarchy.parents.items():
            if not parent_ids:
                continue
            child = self.get(child_id)
            points = design_points(child) if design is None else list(design)
            if not points:
                report.notes.append(
                    f"{child_id}: no design point could be derived from its "
                    "validity conditions")
                continue
            for parent_id in parent_ids:
                parent = self.get(parent_id)
                for point in points:
                    try:
                        child_result = child.predict(point)
                        parent_result = parent.predict(point)
                    except ValueError as exc:
                        report.notes.append(
                            f"{child_id} <- {parent_id} at {point}: {exc}")
                        continue
                    if not child_result.valid or not parent_result.valid:
                        report.notes.append(
                            f"{child_id} <- {parent_id} at {point}: "
                            "one prediction is outside its validity conditions")
                        continue
                    report.checked_points += 1
                    common = set(child_result.values) & set(parent_result.values)
                    for output in sorted(common):
                        child_value = float(child_result.values[output])
                        parent_value = float(parent_result.values[output])
                        error = abs(child_value - parent_value) / max(
                            abs(child_value), abs(parent_value), 1e-12)
                        report.checked_outputs += 1
                        if error > rtol:
                            report.inconsistencies.append(LevelInconsistency(
                                child_id=child_id, parent_id=parent_id,
                                output=output, child_value=child_value,
                                parent_value=parent_value, relative_error=error))
        if report.checked_outputs == 0:
            report.notes.append(
                "no comparable algebraic prediction was available across levels")
        return report

    def explain_from_deeper_principles(
        self,
        mechanism_id: str,
        inputs: dict[str, float],
        context: dict[str, Any] | None = None,
        rtol: float = 1e-6,
    ) -> DeeperExplanation:
        """Derive a mechanism's prediction from active lower-level mechanisms."""
        target = self.get(mechanism_id)
        candidates = [mechanism for mechanism in self._mechanisms.values()
                      if mechanism.id != mechanism_id]
        return target.explain_from_deeper_principles(
            candidates, inputs, context, rtol)

    # -- shared principles ---------------------------------------------------
    def register_principle(self, principle: "SharedPrinciple") -> None:
        if principle.source_id not in self._mechanisms:
            raise KeyError(principle.source_id)
        if principle.target_id not in self._mechanisms:
            raise KeyError(principle.target_id)
        self._principles[principle.id] = principle

    def principles(self) -> list["SharedPrinciple"]:
        return list(self._principles.values())

    def principle_for(self, id_a: str, id_b: str) -> "SharedPrinciple | None":
        for principle in self._principles.values():
            if {principle.source_id, principle.target_id} == {id_a, id_b}:
                return principle
        return None

    def has_principle(self, id_a: str, id_b: str) -> bool:
        return self.principle_for(id_a, id_b) is not None

    def producers_of(self, quantity: str) -> list[Mechanism]:
        """Active mechanisms whose laws produce ``quantity``."""
        return [m for m in self._mechanisms.values()
                if m.status == "active"
                and any(quantity in law.outputs for law in m.laws)]

    def explain(self, quantity: str) -> dict[str, Any]:
        """Explain which active mechanisms produce a quantity and what they depend on."""
        producers = self.producers_of(quantity)
        return {
            "quantity": quantity,
            "producers": [m.id for m in producers],
            "dependencies": {m.id: sorted(self.dependency_closure(m.id))
                             for m in producers},
            "evidence": sorted({eid for m in producers for eid in m.evidence_ids}),
            "validity": {m.id: [condition.description for condition in m.validity_conditions]
                         for m in producers},
            "limitations": {m.id: list(m.limitations) for m in producers},
        }

    def _direct_dependents(self, mechanism_id: str) -> set[str]:
        target = self.get(mechanism_id)
        outputs = {out for law in target.laws for out in law.outputs}
        dependents: set[str] = set()
        for other_id, other in self._mechanisms.items():
            if other_id == mechanism_id:
                continue
            if any(set(law.inputs) & outputs for law in other.laws):
                dependents.add(other_id)
            if mechanism_id in self.parts_of(other_id):
                dependents.add(other_id)
        return dependents

    def _invalidate_dependents(self, mechanism_id: str, reason: str = "",
                               initial: set[str] | None = None) -> list[str]:
        """Invalidate every mechanism that transitively depends on ``mechanism_id``.

        The mechanism itself is never included: :meth:`invalidate` marks the
        named mechanism, while :meth:`replace` must keep the newly installed
        revision active and invalidate only its dependents.  ``initial`` lets
        :meth:`replace` include dependents of the *old* output set even when
        the new revision produces different quantities.
        """
        affected: list[str] = []
        stack = list(self._direct_dependents(mechanism_id) if initial is None else initial)
        while stack:
            current = stack.pop()
            if current in affected:
                continue
            mechanism = self.get(current)
            mechanism.status = "invalidated"
            mechanism.invalidated_by = mechanism_id
            if reason:
                mechanism.limitations.append(f"invalidated by {mechanism_id}: {reason}")
            affected.append(current)
            stack.extend(self._direct_dependents(current))
        return affected

    def invalidate(self, mechanism_id: str, reason: str = "") -> list[str]:
        """Invalidate a mechanism and recursively every dependent mechanism."""
        target = self.get(mechanism_id)
        target.status = "invalidated"
        target.invalidated_by = target.invalidated_by or mechanism_id
        if reason and reason not in target.limitations:
            target.limitations.append(f"invalidated: {reason}")
        return [mechanism_id, *self._invalidate_dependents(mechanism_id, reason)]

    def propagate_confidence(self, mechanism_id: str, memory: Any,
                             evidence_id: str, *, supports: bool = True,
                             amount: float = 0.1,
                             decay: float = 0.5) -> dict[str, float]:
        """Propagate one evidence record's trust update through dependents.

        The named mechanism receives the full update; each dependent receives
        a decayed update because it inherits only part of the evidence.  Items
        absent from memory are skipped and the returned map records exactly
        which mechanisms were updated.
        """
        if amount < 0.0:
            raise ValueError("amount must be non-negative")
        if not 0.0 <= decay <= 1.0:
            raise ValueError("decay must lie in [0, 1]")
        self.get(mechanism_id)
        updated: dict[str, float] = {}
        visited: set[str] = set()

        def visit(current_id: str, delta: float) -> None:
            if current_id in visited:
                return
            visited.add(current_id)
            try:
                updated[current_id] = memory.propagate_confidence(
                    current_id, evidence_id, supports=supports,
                    amount=abs(delta))
            except KeyError:
                pass
            for dependent in self._direct_dependents(current_id):
                visit(dependent, abs(delta) * decay)

        visit(mechanism_id, amount)
        return updated

    def replace(self, old_id: str, new_mechanism: Mechanism,
                reason: str = "", invalidate_dependents: bool = True) -> list[str]:
        """Replace an active mechanism with a new revision and propagate invalidation.

        The replacement keeps the id and stays active; only mechanisms that
        depended on the old revision are invalidated.  Marking the replacement
        itself invalidated would silently destroy the correction it represents.
        """
        if new_mechanism.id != old_id:
            raise ValueError("replacement must keep the same mechanism id")
        if new_mechanism.status != "active":
            raise ValueError("replacement mechanism must be active")
        problems = new_mechanism.validate()
        if problems:
            raise ValueError(f"invalid replacement {old_id!r}: {problems}")
        if new_mechanism.unit_map:
            from ..consistency.checker import check_mechanism_units

            unit_report = check_mechanism_units([new_mechanism])
            if not unit_report.is_consistent:
                raise ValueError(
                    f"invalid replacement {old_id!r}: unit consistency failed: "
                    f"{[finding.message for finding in unit_report.findings]}")
        old = self.get(old_id)
        old_dependents = self._direct_dependents(old_id)
        old.status = "superseded"
        self._history.setdefault(old_id, []).append(old)
        new_mechanism.revision = old.revision + 1
        new_mechanism.supersedes = old.id
        self._mechanisms[old_id] = new_mechanism
        if not invalidate_dependents:
            return []
        new_dependents = self._direct_dependents(old_id)
        return self._invalidate_dependents(
            old_id, reason or f"replaced by revision {new_mechanism.revision}",
            initial=old_dependents | new_dependents)

    def history(self, mechanism_id: str) -> list[Mechanism]:
        """Archived revisions followed by the current mechanism, if present."""
        archived = list(self._history.get(mechanism_id, []))
        if mechanism_id in self._mechanisms:
            archived.append(self._mechanisms[mechanism_id])
        return archived

    def compress(self, mechanism_id: str,
                 design: list[dict[str, float]] | None = None,
                 rtol: float = 1e-2, atol: float = 1e-9,
                 invalidate_dependents: bool = True) -> "CompressionResult":
        """Compress an active mechanism and install it as a new revision.

        The candidate must be smaller and must reproduce the original
        predictions on the design grid.  A rejected attempt leaves the network
        unchanged.
        """
        from .compression import compress_mechanism

        target = self.get(mechanism_id)
        if target.status != "active":
            raise ValueError("only active mechanisms can be compressed")
        result = compress_mechanism(target, design, rtol, atol)
        if not result.accepted:
            return result
        self.replace(mechanism_id, result.mechanism,
                     reason="compressed by removing neutral parameters",
                     invalidate_dependents=invalidate_dependents)
        result.mechanism = self.get(mechanism_id)
        return result

    def compress_for_understanding(
        self,
        mechanism_id: str,
        design: list[dict[str, float]] | None = None,
        rtol: float = 1e-2,
        atol: float = 1e-9,
        invalidate_dependents: bool = True,
    ) -> UnderstandingCompressionResult:
        """Compress a mechanism while preserving its explanatory structure.

        Three conservative steps run in order: remove neutral parameters,
        remove validity conditions implied by another condition, and remove
        entities that no law, edge, relation, condition or unit map uses.
        Every step must validate, reduce complexity and reproduce the
        predictions on the design grid; causal edges are never removed.
        """
        if rtol < 0.0 or atol < 0.0:
            raise ValueError("rtol and atol must be non-negative")
        from .compression import compress_mechanism, design_points, prediction_error

        target = self.get(mechanism_id)
        if target.status != "active":
            raise ValueError("only active mechanisms can be compressed")
        points = design_points(target) if design is None else list(design)
        result = UnderstandingCompressionResult(
            original=target, mechanism=target, accepted=False)
        if not points:
            result.notes.append(
                "no design point could be derived from the validity conditions; "
                "compression was not attempted")
            return result

        current = target
        parameter_compression = compress_mechanism(current, points, rtol, atol)
        if parameter_compression.accepted:
            current = parameter_compression.mechanism
            result.removed_parameters.extend(
                parameter_compression.removed_parameters)
            result.steps.append({
                "step": "remove_neutral_parameters",
                "removed": list(parameter_compression.removed_parameters),
                "complexity": current.complexity(),
            })
            result.max_relative_error = parameter_compression.max_relative_error
            result.design_points = parameter_compression.design_points
        else:
            result.notes.extend(parameter_compression.notes)

        redundant = redundant_condition_indices(current.validity_conditions)
        if redundant:
            removed_conditions = [current.validity_conditions[index]
                                  for index in redundant]
            candidate = dataclass_replace(
                current,
                validity_conditions=[condition
                                     for index, condition
                                     in enumerate(current.validity_conditions)
                                     if index not in redundant],
                description=_mark_compressed(current.description),
            )
            error, checked = prediction_error(current, candidate, points, rtol, atol)
            problems = candidate.validate()
            if problems:
                result.notes.append(
                    f"redundant-condition removal rejected: {problems}")
            elif candidate.complexity() >= current.complexity():
                result.notes.append(
                    "redundant-condition removal did not reduce complexity")
            elif error is None:
                result.notes.append(
                    "redundant-condition removal had no valid design point")
            elif error > rtol:
                result.notes.append(
                    f"redundant-condition removal changed predictions "
                    f"(error {error:.3g} > {rtol:g})")
            else:
                result.removed_conditions.extend(
                    condition.description for condition in removed_conditions)
                result.steps.append({
                    "step": "remove_redundant_conditions",
                    "removed": [condition.description
                                for condition in removed_conditions],
                    "complexity": candidate.complexity(),
                })
                result.max_relative_error = max(
                    result.max_relative_error or 0.0, error)
                result.design_points = max(result.design_points, checked)
                current = candidate

        unused = unused_entity_names(current)
        if unused:
            candidate = dataclass_replace(
                current,
                entities=[entity for entity in current.entities
                          if entity.name not in unused],
                description=_mark_compressed(current.description),
            )
            error, checked = prediction_error(current, candidate, points, rtol, atol)
            problems = candidate.validate()
            if problems:
                result.notes.append(f"unused-entity removal rejected: {problems}")
            elif candidate.complexity() >= current.complexity():
                result.notes.append(
                    "unused-entity removal did not reduce complexity")
            elif error is None:
                result.notes.append(
                    "unused-entity removal had no valid design point")
            elif error > rtol:
                result.notes.append(
                    f"unused-entity removal changed predictions "
                    f"(error {error:.3g} > {rtol:g})")
            else:
                result.removed_entities.extend(unused)
                result.steps.append({
                    "step": "remove_unused_entities",
                    "removed": list(unused),
                    "complexity": candidate.complexity(),
                })
                result.max_relative_error = max(
                    result.max_relative_error or 0.0, error)
                result.design_points = max(result.design_points, checked)
                current = candidate

        if not result.steps:
            result.notes.append(
                "no compression step preserved predictions and explanatory "
                "structure")
            return result
        result.accepted = True
        result.mechanism = current
        reason = "understanding compression: " + ", ".join(
            str(step["step"]) for step in result.steps)
        self.replace(mechanism_id, current, reason=reason,
                     invalidate_dependents=invalidate_dependents)
        result.mechanism = self.get(mechanism_id)
        return result

    def abstract(self, mechanism_id: str, inputs: list[str], outputs: list[str],
                 new_id: str | None = None,
                 new_name: str | None = None) -> Mechanism:
        """Eliminate internal variables and expose a reduced mechanism.

        Every desired output is resolved by substituting the producing laws
        until only the declared external inputs remain.  The result is a new
        mechanism whose laws are an explicit interface, not a hidden copy.
        """
        source = self.get(mechanism_id)
        if source.status != "active":
            raise ValueError("only an active mechanism can be abstracted")
        external = list(dict.fromkeys(inputs))
        desired = list(dict.fromkeys(outputs))
        if not desired:
            raise ValueError("abstraction needs at least one output")
        known = source.entity_names()
        for name in external:
            if name not in known:
                raise KeyError(f"unknown external input {name!r}")
        for name in desired:
            if name not in known:
                raise KeyError(f"unknown output {name!r}")
            if name in external:
                raise ValueError(f"output {name!r} cannot also be an external input")

        definitions: dict[str, Expr] = {}
        parameter_map: dict[str, Distribution] = {}
        for law in source.laws:
            for output in law.outputs:
                definitions[output] = law.expressions[output]
            for name, distribution in law.params.items():
                if (name in parameter_map
                        and dist_to_dict(parameter_map[name]) != dist_to_dict(distribution)):
                    raise ValueError(f"parameter {name!r} has conflicting distributions")
                parameter_map[name] = distribution

        def resolve(name: str, stack: list[str]) -> Expr:
            if name in external:
                return Var(name)
            if name in stack:
                raise ValueError(f"cyclic law dependency at {name!r}")
            if name not in definitions:
                raise KeyError(f"no law produces {name!r}")
            expression = definitions[name]
            replacements = {
                variable: resolve(variable, stack + [name])
                for variable in expression.variables()
                if variable not in external
            }
            return substitute(expression, replacements)

        resolved = {output: resolve(output, []) for output in desired}
        used_variables = set().union(*(expr.variables() for expr in resolved.values()))
        extra = used_variables - set(external)
        if extra:
            raise ValueError(f"abstraction left unresolved variables {sorted(extra)}")
        used_parameters = set().union(*(expr.parameters() for expr in resolved.values()))
        missing = used_parameters - set(parameter_map)
        if missing:
            raise KeyError(f"missing parameter distributions for {sorted(missing)}")

        identifier = new_id or f"{source.id}_abstract"
        if identifier in self._mechanisms:
            raise ValueError(f"mechanism {identifier!r} already present")
        laws: list[Law] = []
        for output, expression in resolved.items():
            law_parameters = {name: parameter_map[name]
                              for name in expression.parameters()}
            law_inputs = sorted(expression.variables() & set(external))
            laws.append(Law(
                f"{identifier}_{output}", law_inputs, [output],
                {output: expression}, law_parameters, form="abstracted",
                description=str(expression)))
        used_symbols = set(external) | set(desired) | used_parameters
        conditions = [condition for condition in source.validity_conditions
                      if condition.variable is None or condition.variable in used_symbols]
        unit_map = {name: unit for name, unit in source.unit_map.items()
                    if name in used_symbols}
        predictions = [prediction for prediction in source.predictions
                       if set(prediction.inputs) <= set(external)]
        abstract_edges = [(name, output) for output in desired
                          for name in sorted(resolved[output].variables() & set(external))]
        abstracted = Mechanism(
            id=identifier,
            name=new_name or f"Abstracted {source.name}",
            domain=source.domain,
            description=f"Abstracted from {source.id}: inputs {external}, outputs {desired}",
            entities=[Entity(name) for name in dict.fromkeys(external + desired)],
            laws=laws,
            causal_edges=abstract_edges,
            qualitative_relations=[
                relation for relation in source.qualitative_relations
                if (relation.source, relation.target) in abstract_edges],
            invariants=[
                invariant for invariant in source.invariants
                if invariant.variables <= used_symbols],
            symmetries=[
                symmetry for symmetry in source.symmetries
                if symmetry.left in used_symbols
                and symmetry.right in used_symbols],
            initial_conditions={name: value for name, value in source.initial_conditions.items()
                                if name in used_symbols},
            boundary_conditions={name: value for name, value in source.boundary_conditions.items()
                                 if name in used_symbols},
            validity_conditions=conditions,
            predictions=predictions,
            evidence_ids=list(source.evidence_ids),
            limitations=list(source.limitations) + [
                f"internal variables abstracted from {source.id}"],
            counter_evidence=list(source.counter_evidence),
            unit_map=unit_map,
            abstraction_level=source.abstraction_level + 1,
            derived_from=[source.id],
            residual_sd=source.residual_sd,
        )
        self.add(abstracted)
        self._composition.append((source.id, identifier))
        return abstracted

    # -- analogy -------------------------------------------------------------
    def motifs(self, mechanism_id: str) -> list[dict[str, Any]]:
        return causal_motifs(self.get(mechanism_id))

    def find_shared_structure(self, id_a: str, id_b: str) -> SharedStructure:
        a, b = self.get(id_a), self.get(id_b)
        forms_a = {law.form for law in a.laws if law.form != "generic"}
        forms_b = {law.form for law in b.laws if law.form != "generic"}
        common_forms = forms_a & forms_b

        motifs_a = Counter(m["kind"] for m in causal_motifs(a))
        motifs_b = Counter(m["kind"] for m in causal_motifs(b))
        common_motifs = {
            k: min(motifs_a[k], motifs_b[k]) for k in motifs_a.keys() & motifs_b.keys()
        }

        shapes_a = {_expression_shape(expr) for law in a.laws
                    for expr in law.expressions.values()}
        shapes_b = {_expression_shape(expr) for law in b.laws
                    for expr in law.expressions.values()}
        common_shapes = shapes_a & shapes_b

        union_forms = forms_a | forms_b
        form_score = len(common_forms) / len(union_forms) if union_forms else 0.0
        motif_score = sum(common_motifs.values()) / max(
            sum(motifs_a.values()), sum(motifs_b.values()), 1
        )
        union_shapes = shapes_a | shapes_b
        shape_score = len(common_shapes) / len(union_shapes) if union_shapes else 0.0

        from ..discovery.units import UnitError, law_dimensionless_signature

        def dimension_signatures(mechanism: Mechanism) -> set[tuple[Any, ...]]:
            signatures: set[tuple[Any, ...]] = set()
            for law in mechanism.laws:
                try:
                    signatures |= law_dimensionless_signature(law, mechanism.unit_map)
                except UnitError:
                    continue
            return signatures

        dimensions_a = dimension_signatures(a)
        dimensions_b = dimension_signatures(b)
        common_dimensions = dimensions_a & dimensions_b
        qualitative_a = qualitative_behaviors(a)
        qualitative_b = qualitative_behaviors(b)
        qualitative_measured = bool(qualitative_a) and bool(qualitative_b)
        common_qualitative = (qualitative_a & qualitative_b
                              if qualitative_measured else set())
        if qualitative_measured:
            union_qualitative = qualitative_a | qualitative_b
            qualitative_score = (len(common_qualitative) / len(union_qualitative)
                                 if union_qualitative else 0.0)
        else:
            qualitative_score = 0.0
        if dimensions_a and dimensions_b:
            union_dimensions = dimensions_a | dimensions_b
            dimension_score = len(common_dimensions) / len(union_dimensions)
            if qualitative_measured:
                score = (0.25 * form_score + 0.15 * motif_score
                         + 0.25 * shape_score + 0.15 * dimension_score
                         + 0.20 * qualitative_score)
            else:
                score = (0.30 * form_score + 0.20 * motif_score
                         + 0.30 * shape_score + 0.20 * dimension_score)
        else:
            dimension_score = 0.0
            if qualitative_measured:
                score = (0.30 * form_score + 0.20 * motif_score
                         + 0.30 * shape_score + 0.20 * qualitative_score)
            else:
                score = 0.35 * form_score + 0.25 * motif_score + 0.40 * shape_score
        parts = []
        if common_forms:
            parts.append(f"shared law forms: {sorted(common_forms)}")
        if common_motifs:
            parts.append(f"shared causal motifs: {common_motifs}")
        if common_shapes:
            parts.append(f"shared expression shapes: {sorted(common_shapes)}")
        if common_dimensions:
            parts.append(f"shared dimensionless signatures: {sorted(common_dimensions)}")
        if common_qualitative:
            parts.append(f"shared qualitative behaviours: {sorted(common_qualitative)}")
        if qualitative_measured and not common_qualitative:
            parts.append("qualitative behaviour was measured but does not agree")
        if not qualitative_measured:
            parts.append("qualitative behaviour unmeasured (missing validity conditions)")
        explanation = "; ".join(parts) if parts else "no shared structure above threshold"
        return SharedStructure(
            common_law_forms=common_forms,
            common_motif_kinds=common_motifs,
            common_expression_shapes=common_shapes,
            common_dimensionless_signatures=common_dimensions,
            common_qualitative_behaviors=common_qualitative,
            qualitative_measured=qualitative_measured,
            score=float(score),
            explanation=explanation,
        )

    def cross_domain_links(self, threshold: float = 0.5) -> list[tuple[str, str, SharedStructure]]:
        """All mechanism pairs from different domains sharing structure."""
        links = []
        for (ia, ma), (ib, mb) in combinations(self._mechanisms.items(), 2):
            if ma.status != "active" or mb.status != "active":
                continue
            if ma.domain == mb.domain:
                continue
            shared = self.find_shared_structure(ia, ib)
            if shared.score >= threshold:
                links.append((ia, ib, shared))
        return links

    def specialize(self, principle: "SharedPrinciple",
                   train: dict[str, np.ndarray],
                   holdout: dict[str, np.ndarray] | None = None,
                   tolerance: float = 0.05,
                   transfer_result: Any | None = None,
                   mechanism_id: str | None = None,
                   evidence_ids: list[str] | None = None) -> Any:
        """Derive and install a target-domain mechanism from a shared principle.

        The principle supplies the expression with roles; the target data
        supplies the names and refit constants.  Installation happens only when
        the transfer beats the constant baseline and stays within tolerance.
        """
        from .unification import SpecializationResult

        transfer = (transfer_result if transfer_result is not None
                    else principle.transfer(train, holdout, tolerance))
        if not transfer.transferred:
            return SpecializationResult(
                principle.id, None, transfer, False,
                "principle did not transfer to the target data")
        output = principle.target_name(principle.output_role)
        inputs = [principle.target_name(role)
                  for role in principle.input_roles]
        parameter_names = [principle.target_name(role)
                           for role in principle.parameter_roles]
        expression = principle.target_expression()
        params: dict[str, Distribution] = {}
        for name in parameter_names:
            value = float(transfer.fitted_parameters[name])
            sd = float(transfer.parameter_sd.get(name, 0.0))
            params[name] = Gaussian([value], [[max(sd * sd, 1e-12)]])
        law = Law(
            f"{principle.id}_specialized", inputs, [output],
            {output: expression}, params, form=principle.form,
            description=f"specialized from {principle.id}: {expression}")
        validity: list[ValidityCondition] = []
        for name in inputs:
            if name not in train:
                continue
            values = np.asarray(train[name], dtype=float)
            low = float(np.min(values))
            high = float(np.max(values))
            if high > low:
                validity.append(ValidityCondition.in_range(name, low, high))
        source = self.get(principle.source_id)
        target = self._mechanisms.get(principle.target_id)
        identifier = mechanism_id or f"{principle.target_id}_specialized"
        mechanism = Mechanism(
            id=identifier,
            name=f"Specialized {output} law",
            domain=target.domain if target is not None else f"principle:{principle.id}",
            description=(
                f"Specialized from shared principle {principle.id} "
                f"({principle.source_id} -> {principle.target_id})"),
            entities=[Entity(name) for name in dict.fromkeys([*inputs, output])],
            laws=[law],
            causal_edges=[(name, output) for name in inputs],
            validity_conditions=validity,
            evidence_ids=list(evidence_ids or []),
            limitations=[
                f"specialized from shared principle {principle.id}; constants "
                "refit on target data",
                "transfer is measured against a constant baseline; it is not "
                "an independent causal identification",
            ],
            abstraction_level=source.abstraction_level + 1,
            derived_from=[principle.source_id],
        )
        problems = mechanism.validate()
        if problems:
            return SpecializationResult(
                principle.id, None, transfer, False,
                f"specialized mechanism is malformed: {problems}")
        try:
            self.get(identifier)
        except KeyError:
            self.add(mechanism)
        else:
            self.replace(identifier, mechanism,
                         reason="specialized from shared principle")
        installed = self.get(identifier)
        return SpecializationResult(
            principle.id, installed, transfer, True,
            f"installed specialized mechanism {identifier}")

    def unify(self, id_a: str, id_b: str,
              min_score: float = 0.5) -> "SharedPrinciple | None":
        """Build a transferable role-level principle from two mechanisms.

        Returns ``None`` when the shared structure is superficial or the
        expression trees cannot be aligned exactly.
        """
        from .unification import build_shared_principle

        shared = self.find_shared_structure(id_a, id_b)
        return build_shared_principle(self.get(id_a), self.get(id_b),
                                      shared, min_score)


def causal_motifs(mechanism: Mechanism) -> list[dict[str, Any]]:
    """Classify every induced three-node causal motif (chain/fork/collider)."""
    nodes = sorted(mechanism.entity_names())
    edges = {(a, b) for a, b in mechanism.causal_edges if a != b}
    out: list[dict[str, Any]] = []
    for x, y, z in combinations(nodes, 3):
        sub = {(a, b) for a, b in edges if a in (x, y, z) and b in (x, y, z)}
        if len(sub) != 2:
            continue  # only motifs with exactly two edges are unambiguous
        indeg = Counter(b for _, b in sub)
        outdeg = Counter(a for a, _ in sub)
        if any(v == 2 for v in indeg.values()):
            center = next(n for n, v in indeg.items() if v == 2)
            out.append({"kind": "collider", "center": center, "nodes": (x, y, z)})
        elif any(v == 2 for v in outdeg.values()):
            center = next(n for n, v in outdeg.items() if v == 2)
            out.append({"kind": "fork", "center": center, "nodes": (x, y, z)})
        else:
            middle = next(n for n in (x, y, z) if indeg.get(n) == 1 and outdeg.get(n) == 1)
            out.append({"kind": "chain", "center": middle, "nodes": (x, y, z)})
    return out
