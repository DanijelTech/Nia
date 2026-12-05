"""Bounded evolutionary loop over mechanism genomes.

The engine is deliberately conservative:

* children are validated mechanisms, never generated code;
* every evaluation is explicit and counted;
* the archive and lineage are bounded;
* a stop switch, time budget, evaluation budget, resource governor and branch
  limit can end the run;
* selection is by a documented fitness that weights falsification survival,
  explanatory depth and validity coverage, not prediction alone.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from ..resources import ResourceError, ResourceGovernor
from .archive import EvolutionArchive
from .evaluation import EvolutionEvaluation
from .genome import MechanismGenome
from .lineage import LineageStore
from .selection import ScoredGenome, best_of, select_parent, select_survivors
from .variation import MechanismVariator


@dataclass(frozen=True)
class EvolutionConfig:
    population_size: int = 20
    generations: int = 10
    offspring_per_generation: int = 2
    max_evaluations: int = 500
    max_seconds: float | None = None
    archive_size: int = 50
    tournament_size: int = 3
    seed: int = 0

    def __post_init__(self) -> None:
        if self.population_size < 1:
            raise ValueError("population_size must be positive")
        if self.generations < 0:
            raise ValueError("generations must be non-negative")
        if self.offspring_per_generation < 1:
            raise ValueError("offspring_per_generation must be positive")
        if self.max_evaluations < 1:
            raise ValueError("max_evaluations must be positive")
        if self.max_seconds is not None and self.max_seconds <= 0.0:
            raise ValueError("max_seconds must be positive")
        if self.archive_size < 1:
            raise ValueError("archive_size must be positive")
        if self.tournament_size < 1:
            raise ValueError("tournament_size must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "population_size": self.population_size,
            "generations": self.generations,
            "offspring_per_generation": self.offspring_per_generation,
            "max_evaluations": self.max_evaluations,
            "max_seconds": self.max_seconds,
            "archive_size": self.archive_size,
            "tournament_size": self.tournament_size,
            "seed": self.seed,
        }


@dataclass
class EvolutionReport:
    best: MechanismGenome | None
    best_evaluation: EvolutionEvaluation | None
    population: list[ScoredGenome] = field(default_factory=list)
    archive: dict[str, Any] = field(default_factory=dict)
    lineage: dict[str, Any] = field(default_factory=dict)
    generations: int = 0
    evaluations: int = 0
    stopped_because: str = "max_generations"
    config: dict[str, Any] = field(default_factory=dict)
    decisions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "best": None if self.best is None else self.best.to_dict(),
            "best_evaluation": (
                None if self.best_evaluation is None
                else self.best_evaluation.to_dict()),
            "population": [
                {"genome": genome.to_dict(), "evaluation": evaluation.to_dict()}
                for genome, evaluation in self.population
            ],
            "archive": dict(self.archive),
            "lineage": dict(self.lineage),
            "generations": self.generations,
            "evaluations": self.evaluations,
            "stopped_because": self.stopped_because,
            "config": dict(self.config),
            "decisions": list(self.decisions),
        }


class EvolutionEngine:
    def __init__(
        self,
        seeds: Sequence[MechanismGenome],
        evaluator: Callable[[MechanismGenome], EvolutionEvaluation],
        variator: MechanismVariator,
        *,
        config: EvolutionConfig | None = None,
        archive: EvolutionArchive | None = None,
        lineage: LineageStore | None = None,
        governor: ResourceGovernor | None = None,
        stop_requested: Callable[[], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
        observer: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        if not seeds:
            raise ValueError("evolution needs at least one seed genome")
        self.config = config or EvolutionConfig()
        if len(seeds) > self.config.population_size:
            raise ValueError(
                "seed count exceeds population_size; raise population_size")
        if len(seeds) > self.config.max_evaluations:
            raise ValueError(
                "seed count exceeds max_evaluations; raise max_evaluations")
        self.seeds = list(seeds)
        self.evaluator = evaluator
        self.variator = variator
        self.archive = archive or EvolutionArchive(self.config.archive_size)
        self.lineage = lineage or LineageStore()
        self.governor = governor
        self.stop_requested = stop_requested or (lambda: False)
        self.clock = clock
        self.observer = observer
        self._rng = np.random.default_rng(self.config.seed)
        self._evaluations = 0
        self._cache: dict[str, EvolutionEvaluation] = {}

    def _notify(self, event: str, payload: dict[str, Any]) -> None:
        if self.observer is None:
            return
        try:
            self.observer(event, payload)
        except Exception:
            pass

    def _evaluate(self, genome: MechanismGenome) -> EvolutionEvaluation:
        fingerprint = genome.fingerprint
        cached = self._cache.get(fingerprint)
        if cached is not None:
            return EvolutionEvaluation(
                genome_id=genome.genome_id,
                terms=cached.terms,
                passed_falsification=cached.passed_falsification,
                notes=list(cached.notes),
            )
        evaluation = self.evaluator(genome)
        self._evaluations += 1
        self._cache[fingerprint] = evaluation
        return evaluation

    def run(self) -> EvolutionReport:
        started = self.clock()
        population: list[ScoredGenome] = []
        for seed in self.seeds:
            evaluation = self._evaluate(seed)
            population.append((seed, evaluation))
            self.archive.add(seed, evaluation)
            self.lineage.add(seed, evaluation)
            self._notify("seed", {
                "genome_id": seed.genome_id,
                "evaluation": evaluation.to_dict(),
            })
        generations = 0
        reason = "max_generations"
        while generations < self.config.generations:
            if self.stop_requested():
                reason = "kill_switch"
                break
            if (self.config.max_seconds is not None
                    and self.clock() - started >= self.config.max_seconds):
                reason = "time_budget"
                break
            if self._evaluations >= self.config.max_evaluations:
                reason = "max_evaluations"
                break
            if self.governor is not None:
                try:
                    self.governor.charge_branch("evolution", steps=1)
                except ResourceError:
                    reason = "resource_budget"
                    break
            for _ in range(self.config.offspring_per_generation):
                if self._evaluations >= self.config.max_evaluations:
                    break
                parent = select_parent(
                    population, self._rng, self.config.tournament_size)
                partner = (select_parent(
                    population, self._rng, self.config.tournament_size)
                    if len(population) > 1 else None)
                child = self.variator.propose(parent[0], partner[0] if partner else None)
                if child is None:
                    continue
                evaluation = self._evaluate(child)
                population.append((child, evaluation))
                self.archive.add(child, evaluation)
                self.lineage.add(child, evaluation)
                self._notify("child", {
                    "genome_id": child.genome_id,
                    "parents": list(child.parents),
                    "origin": child.origin,
                    "evaluation": evaluation.to_dict(),
                })
            population = select_survivors(population, self.config.population_size)
            generations += 1
            best_population = best_of(population)
            self._notify("generation", {
                "generation": generations,
                "evaluations": self._evaluations,
                "population_size": len(population),
                "best_total": (None if best_population is None
                               else best_population[1].terms.total),
            })
            if self._evaluations >= self.config.max_evaluations:
                reason = "max_evaluations"
                break

        archive_best = self.archive.best()
        population_best = best_of(population)
        candidates = []
        if archive_best is not None:
            candidates.append((archive_best.genome, archive_best.evaluation))
        if population_best is not None:
            candidates.append(population_best)
        best = (min(candidates, key=lambda item: item[1].terms.total)
                if candidates else None)
        selected_ids = {genome.genome_id for genome, _ in population}
        selected_ids.update(
            entry.genome.genome_id for entry in self.archive.entries())
        decisions = []
        for record in self.lineage.records:
            selected = record.genome_id in selected_ids
            decisions.append({
                "genome_id": record.genome_id,
                "parents": list(record.parents),
                "origin": record.origin,
                "generation": record.generation,
                "total": record.total,
                "passed_falsification": record.passed_falsification,
                "selected": selected,
                "reason": ("selected for the final population or archive"
                           if selected else
                           "not selected: higher total or replaced by a "
                           "better structure"),
            })
        return EvolutionReport(
            best=best[0] if best else None,
            best_evaluation=best[1] if best else None,
            population=population,
            archive=self.archive.to_dict(),
            lineage=self.lineage.to_dict(),
            generations=generations,
            evaluations=self._evaluations,
            stopped_because=reason,
            config=self.config.to_dict(),
            decisions=decisions,
        )
