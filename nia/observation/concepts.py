"""Concept graph grounded in declared structured sources.

A concept is an entity, quantity, unit or source.  Edges are declared
relationships such as "source provides quantity", "quantity has unit" or
"quantity is a declared input of target".  The graph is bounded and carries
provenance; it is not a free-text knowledge base and it never stores raw data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from ..data.sources import RemoteSource


@dataclass(frozen=True)
class Concept:
    id: str
    name: str
    kind: str
    unit: str = ""
    aliases: tuple[str, ...] = ()
    source: str = ""
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_KINDS = frozenset({"entity", "quantity", "unit", "source"})

    def __post_init__(self) -> None:
        if not self.id or not self.name:
            raise ValueError("concept id and name must not be empty")
        if self.kind not in self.VALID_KINDS:
            raise ValueError(f"unknown concept kind {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "unit": self.unit,
            "aliases": list(self.aliases),
            "source": self.source,
            "description": self.description,
            "metadata": dict(self.metadata),
        }

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> "Concept":
        return Concept(
            id=str(payload["id"]), name=str(payload["name"]),
            kind=str(payload["kind"]), unit=str(payload.get("unit", "")),
            aliases=tuple(str(item) for item in payload.get("aliases", [])),
            source=str(payload.get("source", "")),
            description=str(payload.get("description", "")),
            metadata=dict(payload.get("metadata", {})))


@dataclass(frozen=True)
class ConceptEdge:
    source: str
    target: str
    relation: str
    confidence: float = 1.0
    provenance: str = ""

    def __post_init__(self) -> None:
        if not self.source or not self.target:
            raise ValueError("concept edge needs source and target")
        if self.source == self.target:
            raise ValueError("a concept edge cannot be self-referential")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("concept edge confidence must lie in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "relation": self.relation,
            "confidence": self.confidence,
            "provenance": self.provenance,
        }

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> "ConceptEdge":
        return ConceptEdge(
            source=str(payload["source"]), target=str(payload["target"]),
            relation=str(payload["relation"]),
            confidence=float(payload.get("confidence", 1.0)),
            provenance=str(payload.get("provenance", "")))


class ConceptGraph:
    def __init__(self, max_nodes: int = 500, max_edges: int = 2000) -> None:
        if max_nodes < 1 or max_edges < 1:
            raise ValueError("concept graph limits must be positive")
        self.max_nodes = max_nodes
        self.max_edges = max_edges
        self._nodes: dict[str, Concept] = {}
        self._edges: dict[tuple[str, str, str], ConceptEdge] = {}

    def __len__(self) -> int:
        return len(self._nodes)

    def add_node(self, concept: Concept) -> bool:
        existing = self._nodes.get(concept.id)
        if existing is not None:
            if existing != concept:
                raise ValueError(
                    f"conflicting definitions for concept {concept.id!r}")
            return False
        if len(self._nodes) >= self.max_nodes:
            raise ValueError(
                f"concept graph reached max_nodes={self.max_nodes}")
        self._nodes[concept.id] = concept
        return True

    def add_edge(self, edge: ConceptEdge) -> bool:
        if edge.source not in self._nodes or edge.target not in self._nodes:
            raise ValueError(
                f"concept edge endpoints are missing: {edge.source!r} -> {edge.target!r}")
        key = (edge.source, edge.target, edge.relation)
        existing = self._edges.get(key)
        if existing is not None:
            if existing != edge:
                raise ValueError(
                    f"conflicting edge {key[0]!r} -{key[2]}-> {key[1]!r}")
            return False
        if len(self._edges) >= self.max_edges:
            raise ValueError(
                f"concept graph reached max_edges={self.max_edges}")
        self._edges[key] = edge
        return True

    def node(self, concept_id: str) -> Concept:
        try:
            return self._nodes[concept_id]
        except KeyError as exc:
            raise KeyError(f"unknown concept {concept_id!r}") from exc

    def nodes(self) -> list[Concept]:
        return sorted(self._nodes.values(), key=lambda item: item.id)

    def edges(self) -> list[ConceptEdge]:
        return sorted(self._edges.values(),
                      key=lambda item: (item.source, item.target, item.relation))

    def find(self, name: str) -> list[Concept]:
        lowered = name.lower()
        return [concept for concept in self._nodes.values()
                if concept.name.lower() == lowered
                or lowered in {alias.lower() for alias in concept.aliases}]

    def neighbors(self, concept_id: str,
                  relation: str | None = None) -> list[Concept]:
        result: list[Concept] = []
        for edge in self._edges.values():
            if edge.source != concept_id:
                continue
            if relation is not None and edge.relation != relation:
                continue
            result.append(self._nodes[edge.target])
        return sorted(result, key=lambda item: item.id)

    def merge(self, other: "ConceptGraph") -> None:
        for concept in other.nodes():
            self.add_node(concept)
        for edge in other.edges():
            self.add_edge(edge)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_nodes": self.max_nodes,
            "max_edges": self.max_edges,
            "nodes": [concept.to_dict() for concept in self.nodes()],
            "edges": [edge.to_dict() for edge in self.edges()],
        }

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> "ConceptGraph":
        graph = ConceptGraph(
            max_nodes=int(payload.get("max_nodes", 500)),
            max_edges=int(payload.get("max_edges", 2000)))
        for node in payload.get("nodes", []):
            graph.add_node(Concept.from_dict(node))
        for edge in payload.get("edges", []):
            graph.add_edge(ConceptEdge.from_dict(edge))
        return graph


class ConceptMapper:
    @staticmethod
    def from_source(source: RemoteSource) -> ConceptGraph:
        graph = ConceptGraph()
        source_id = f"source:{source.name}"
        graph.add_node(Concept(
            source_id, source.name, "source", source=source.name,
            description=source.description,
            metadata={"host": source.host, "license": source.license,
                      "citation": source.citation}))
        target = source.schema.target
        for column in source.schema.columns:
            concept_id = f"quantity:{source.name}:{column.name}"
            graph.add_node(Concept(
                concept_id, column.name, "quantity", unit=column.unit,
                source=source.name, description=f"{column.name} ({column.role})",
                metadata={"role": column.role,
                          "minimum": column.minimum,
                          "maximum": column.maximum,
                          "allow_nonfinite": column.allow_nonfinite}))
            graph.add_edge(ConceptEdge(
                source_id, concept_id, "provides",
                provenance=f"schema:{source.name}"))
            if column.unit:
                unit_id = f"unit:{column.unit}"
                if not any(concept.id == unit_id for concept in graph.nodes()):
                    graph.add_node(Concept(
                        unit_id, column.unit, "unit", unit=column.unit))
                graph.add_edge(ConceptEdge(
                    concept_id, unit_id, "has_unit",
                    provenance=f"schema:{source.name}"))
            if column.role == "input" and column.name != target:
                target_id = f"quantity:{source.name}:{target}"
                if target_id in {concept.id for concept in graph.nodes()}:
                    graph.add_edge(ConceptEdge(
                        concept_id, target_id, "declared_input_of",
                        confidence=0.5,
                        provenance=(
                            f"schema:{source.name}; role is not causal "
                            "identification")))
        return graph
