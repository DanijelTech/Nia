"""Typed, serialisable genome around an executable mechanism.

The genome is metadata plus a :class:`~nia.core.mechanism.Mechanism`.  It does
not duplicate the mechanism: it records generation, parents, origin and the
mutation history, and provides a structural fingerprint and behaviour
descriptor used by selection and the quality-diversity archive.

Evolution operates on mechanisms as **data**.  It never generates or executes
Python code; every child is a validated mechanism that still predicts.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from ..core.mechanism import Mechanism


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _parameter_summary(mechanism: Mechanism) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for law in mechanism.laws:
        for name, distribution in law.params.items():
            key = f"{law.name}.{name}"
            summary[key] = {
                "mean": float(distribution.mean()[0]),
                "std": float(distribution.std()[0]),
            }
    return summary


def structural_fingerprint(mechanism: Mechanism) -> str:
    """Stable hash of the structural content, ignoring evidence and revision."""
    payload = {
        "entities": sorted(entity.name for entity in mechanism.entities),
        "laws": [
            {
                "name": law.name,
                "inputs": sorted(law.inputs),
                "outputs": sorted(law.outputs),
                "form": law.form,
                "kind": law.kind,
                "expressions": {output: str(expression)
                                for output, expression in sorted(
                                    law.expressions.items())},
            }
            for law in sorted(mechanism.laws, key=lambda item: item.name)
        ],
        "parameters": _parameter_summary(mechanism),
        "edges": sorted(mechanism.causal_edges),
        "validity": sorted(
            _canonical(condition.to_dict())
            for condition in mechanism.validity_conditions),
        "qualitative": sorted(
            _canonical(relation.to_dict())
            for relation in mechanism.qualitative_relations),
        "units": sorted(mechanism.unit_map.items()),
        "abstraction_level": mechanism.abstraction_level,
    }
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def behaviour_descriptor(mechanism: Mechanism) -> tuple[Any, ...]:
    """Coarse behaviour cell used by the quality-diversity archive."""
    return (
        tuple(sorted({law.form for law in mechanism.laws})),
        tuple(sorted(mechanism.algebraic_outputs())),
        tuple(sorted(mechanism.external_inputs())),
        min(5, mechanism.complexity() // 10),
        bool(mechanism.qualitative_relations),
        bool(mechanism.derived_from),
        mechanism.abstraction_level,
    )


def feature_set(mechanism: Mechanism) -> set[str]:
    """Structural features used for novelty distance."""
    features: set[str] = set()
    for law in mechanism.laws:
        features.add(f"form:{law.form}")
        features.add(f"law:{law.name}:{law.form}")
        for output in law.outputs:
            features.add(f"out:{output}")
        for name in law.inputs:
            features.add(f"in:{name}")
    for source, target in mechanism.causal_edges:
        features.add(f"edge:{source}->{target}")
    for relation in mechanism.qualitative_relations:
        features.add(f"qual:{relation.sign}:{relation.source}->{relation.target}")
    for parent in mechanism.derived_from:
        features.add(f"derived:{parent}")
    if "[compressed]" in mechanism.description:
        features.add("compressed")
    return features


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


@dataclass(frozen=True)
class MechanismGenome:
    genome_id: str
    mechanism: Mechanism
    generation: int = 0
    parents: tuple[str, ...] = ()
    origin: str = "seed"
    mutation_log: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.genome_id:
            raise ValueError("genome_id must not be empty")
        if self.generation < 0:
            raise ValueError("generation must be non-negative")
        if self.genome_id in self.parents:
            raise ValueError("a genome cannot be its own parent")
        if len(set(self.parents)) != len(self.parents):
            raise ValueError("parent ids must be unique")
        problems = self.mechanism.validate()
        if problems:
            raise ValueError(
                f"genome {self.genome_id!r} carries an invalid mechanism: {problems}")

    @classmethod
    def from_mechanism(cls, mechanism: Mechanism, genome_id: str | None = None,
                       generation: int = 0, origin: str = "seed") -> "MechanismGenome":
        return cls(
            genome_id=genome_id or mechanism.id,
            mechanism=mechanism,
            generation=generation,
            origin=origin,
        )

    @property
    def fingerprint(self) -> str:
        return structural_fingerprint(self.mechanism)

    def child(self, mechanism: Mechanism, origin: str,
              mutation: str) -> "MechanismGenome":
        return MechanismGenome(
            genome_id=f"{self.genome_id}~{origin}~{self.generation + 1}",
            mechanism=mechanism,
            generation=self.generation + 1,
            parents=(self.genome_id,),
            origin=origin,
            mutation_log=(*self.mutation_log, mutation),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome_id": self.genome_id,
            "mechanism": self.mechanism.to_dict(),
            "generation": self.generation,
            "parents": list(self.parents),
            "origin": self.origin,
            "mutation_log": list(self.mutation_log),
            "fingerprint": self.fingerprint,
            "behaviour": list(behaviour_descriptor(self.mechanism)),
        }

    @staticmethod
    def from_dict(payload: dict[str, Any]) -> "MechanismGenome":
        return MechanismGenome(
            genome_id=str(payload["genome_id"]),
            mechanism=Mechanism.from_dict(payload["mechanism"]),
            generation=int(payload.get("generation", 0)),
            parents=tuple(str(parent) for parent in payload.get("parents", [])),
            origin=str(payload.get("origin", "seed")),
            mutation_log=tuple(str(item) for item in payload.get("mutation_log", [])),
        )
