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

from .mechanism import Entity, Mechanism, Relation, ValidityCondition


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
        parts = [self.get(p) for p in part_ids]
        outputs: set[str] = set()
        entities: dict[str, Entity] = {}
        relations: list[Relation] = []
        laws = []
        edges: list[tuple[str, str]] = []
        conditions: list[ValidityCondition] = []
        evidence: list[str] = []
        limitations: list[str] = []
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
                if ent.name in entities and entities[ent.name] != ent:
                    raise ValueError(f"entity {ent.name!r} defined inconsistently across parts")
                entities[ent.name] = ent
            relations.extend(r for r in part.relations if r not in relations)
            for e in part.causal_edges:
                if e not in edges:
                    edges.append(e)
            conditions.extend(part.validity_conditions)
            evidence.extend(part.evidence_ids)
            limitations.extend(part.limitations)

        composite = Mechanism(
            id=new_id,
            name=new_name,
            domain="composite",
            description=description,
            entities=list(entities.values()),
            relations=relations,
            laws=laws,
            causal_edges=edges,
            validity_conditions=conditions,
            evidence_ids=sorted(set(evidence)),
            limitations=sorted(set(limitations)),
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
    def motifs(self, mechanism_id: str) -> list[dict]:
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


def causal_motifs(mechanism: Mechanism) -> list[dict]:
    """Classify every induced three-node causal motif (chain/fork/collider)."""
    nodes = sorted(mechanism.entity_names())
    edges = {(a, b) for a, b in mechanism.causal_edges if a != b}
    out: list[dict] = []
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
