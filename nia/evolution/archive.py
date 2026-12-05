"""Bounded quality-diversity archive for mechanism evolution.

The archive keeps the best mechanism per coarse behaviour cell and uses
structural Jaccard distance for novelty.  It is deliberately bounded: the
archive is a diversity memory, not an unbounded store of every candidate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .evaluation import EvolutionEvaluation
from .genome import (
    MechanismGenome, behaviour_descriptor, feature_set, jaccard,
)


@dataclass
class ArchiveEntry:
    genome: MechanismGenome
    evaluation: EvolutionEvaluation

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome": self.genome.to_dict(),
            "evaluation": self.evaluation.to_dict(),
        }


class EvolutionArchive:
    def __init__(self, max_size: int = 50) -> None:
        if max_size < 1:
            raise ValueError("max_size must be positive")
        self.max_size = max_size
        self._cells: dict[tuple[Any, ...], ArchiveEntry] = {}

    def __len__(self) -> int:
        return len(self._cells)

    def add(self, genome: MechanismGenome,
            evaluation: EvolutionEvaluation) -> bool:
        key = behaviour_descriptor(genome.mechanism)
        existing = self._cells.get(key)
        if existing is not None:
            if evaluation.terms.total < existing.evaluation.terms.total:
                self._cells[key] = ArchiveEntry(genome, evaluation)
                return True
            return False
        if len(self._cells) < self.max_size:
            self._cells[key] = ArchiveEntry(genome, evaluation)
            return True
        worst_key, worst = min(
            self._cells.items(), key=lambda item: item[1].evaluation.terms.total)
        if evaluation.terms.total < worst.evaluation.terms.total:
            del self._cells[worst_key]
            self._cells[key] = ArchiveEntry(genome, evaluation)
            return True
        return False

    def novelty(self, genome: MechanismGenome) -> float:
        if not self._cells:
            return 1.0
        features = feature_set(genome.mechanism)
        closest = max(
            jaccard(features, feature_set(entry.genome.mechanism))
            for entry in self._cells.values())
        return 1.0 - closest

    def best(self) -> ArchiveEntry | None:
        if not self._cells:
            return None
        return min(self._cells.values(),
                   key=lambda entry: entry.evaluation.terms.total)

    def entries(self) -> list[ArchiveEntry]:
        return sorted(self._cells.values(),
                      key=lambda entry: entry.evaluation.terms.total)

    def to_dict(self) -> dict[str, Any]:
        return {
            "size": len(self._cells),
            "max_size": self.max_size,
            "entries": [entry.to_dict() for entry in self.entries()],
        }
