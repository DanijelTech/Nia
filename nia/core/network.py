"""The mechanism network: composition, dependency and cross-domain analogy.

Isolated mechanisms are not understanding.  NIA must be able to compose
mechanisms into larger models, trace which sub-mechanisms a conclusion
depends on, and recognise when two mechanisms share a deeper principle rather
than a superficial resemblance.  This module implements those operations on
an explicit graph; no operation silently drops a mechanism or an edge.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from typing import TYPE_CHECKING, Any

from ..expression import Binary, Const, Expr, Param, Unary, Var, substitute
from ..serialization import dist_to_dict
from ..uncertainty import Distribution
from .mechanism import Entity, Law, Mechanism, Relation, ValidityCondition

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
    score: float = 0.0
    explanation: str = ""


class MechanismNetwork:
    def __init__(self) -> None:
        self._mechanisms: dict[str, Mechanism] = {}
        self._composition: list[tuple[str, str]] = []  # (part_id, composite_id)
        self._history: dict[str, list[Mechanism]] = {}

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
            math_description=" ; ".join(math_parts),
            initial_conditions=initial_conditions,
            boundary_conditions=boundary_conditions,
            validity_conditions=conditions,
            predictions=predictions,
            evidence_ids=sorted(set(evidence)),
            limitations=sorted(set(limitations)),
            counter_evidence=sorted(set(counter_evidence)),
            unit_map=unit_map,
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
        abstracted = Mechanism(
            id=identifier,
            name=new_name or f"Abstracted {source.name}",
            domain=source.domain,
            description=f"Abstracted from {source.id}: inputs {external}, outputs {desired}",
            entities=[Entity(name) for name in dict.fromkeys(external + desired)],
            laws=laws,
            causal_edges=[(name, output) for output in desired
                          for name in sorted(resolved[output].variables() & set(external))],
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
        if dimensions_a and dimensions_b:
            union_dimensions = dimensions_a | dimensions_b
            dimension_score = len(common_dimensions) / len(union_dimensions)
            score = (0.30 * form_score + 0.20 * motif_score
                     + 0.30 * shape_score + 0.20 * dimension_score)
        else:
            dimension_score = 0.0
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
        explanation = "; ".join(parts) if parts else "no shared structure above threshold"
        return SharedStructure(common_forms, common_motifs, common_shapes,
                               common_dimensions, float(score), explanation)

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
