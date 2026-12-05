"""Bounded lineage memory for mechanism evolution."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .evaluation import EvolutionEvaluation
from .genome import MechanismGenome


@dataclass(frozen=True)
class LineageRecord:
    genome_id: str
    parents: tuple[str, ...]
    generation: int
    origin: str
    mutation_log: tuple[str, ...]
    total: float
    passed_falsification: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome_id": self.genome_id,
            "parents": list(self.parents),
            "generation": self.generation,
            "origin": self.origin,
            "mutation_log": list(self.mutation_log),
            "total": self.total,
            "passed_falsification": self.passed_falsification,
        }


@dataclass
class LineageStore:
    max_records: int = 1000
    records: list[LineageRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.max_records < 1:
            raise ValueError("max_records must be positive")

    def add(self, genome: MechanismGenome,
            evaluation: EvolutionEvaluation) -> None:
        self.records.append(LineageRecord(
            genome_id=genome.genome_id,
            parents=tuple(genome.parents),
            generation=genome.generation,
            origin=genome.origin,
            mutation_log=tuple(genome.mutation_log),
            total=evaluation.terms.total,
            passed_falsification=evaluation.passed_falsification,
        ))
        if len(self.records) > self.max_records:
            del self.records[: len(self.records) - self.max_records]

    def to_dict(self) -> dict[str, Any]:
        return {
            "records": [record.to_dict() for record in self.records],
            "max_records": self.max_records,
        }
