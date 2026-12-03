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
from typing import Any

from ..serialization import dist_to_dict
from .mechanism import Entity, Mechanism, Relation, ValidityCondition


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


@dataclass
class SharedStructure:
    """Result of comparing two mechanisms for a common underlying structure."""

    common_law_forms: set[str] = field(default_factory=set)
    common_motif_kinds: dict[str, int] = field(default_factory=dict)
    score: float = 0.0
    explanation: str = ""


class MechanismNetwork:
    def __init__(self) -> None:
        self._mechanisms: dict[str, Mechanism] = {}
        self._composition: list[tuple[str, str]] = []  # (part_id, composite_id)

    # -- basic graph ---------------------------------------------------------
    def add(self, mechanism: Mechanism, validate: bool = True) -> None:
        if mechanism.id in self._mechanisms:
            raise ValueError(f"mechanism {mechanism.id!r} already present")
        if validate:
            problems = mechanism.validate()
            if problems:
                raise ValueError(f"invalid mechanism {mechanism.id!r}: {problems}")
        self._mechanisms[mechanism.id] = mechanism

    def remove(self, mechanism_id: str) -> Mechanism:
        if mechanism_id not in self._mechanisms:
            raise KeyError(mechanism_id)
        self._composition = [(a, b) for a, b in self._composition if mechanism_id not in (a, b)]
        return self._mechanisms.pop(mechanism_id)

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

        union_forms = forms_a | forms_b
        form_score = len(common_forms) / len(union_forms) if union_forms else 0.0
        motif_score = sum(common_motifs.values()) / max(
            sum(motifs_a.values()), sum(motifs_b.values()), 1
        )
        score = 0.6 * form_score + 0.4 * motif_score
        parts = []
        if common_forms:
            parts.append(f"shared law forms: {sorted(common_forms)}")
        if common_motifs:
            parts.append(f"shared causal motifs: {common_motifs}")
        explanation = "; ".join(parts) if parts else "no shared structure above threshold"
        return SharedStructure(common_forms, common_motifs, float(score), explanation)

    def cross_domain_links(self, threshold: float = 0.5) -> list[tuple[str, str, SharedStructure]]:
        """All mechanism pairs from different domains sharing structure."""
        links = []
        for (ia, ma), (ib, mb) in combinations(self._mechanisms.items(), 2):
            if ma.domain == mb.domain:
                continue
            shared = self.find_shared_structure(ia, ib)
            if shared.score >= threshold:
                links.append((ia, ib, shared))
        return links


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
