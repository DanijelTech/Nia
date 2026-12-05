"""Selection and survival for mechanism evolution."""
from __future__ import annotations

import numpy as np

from .evaluation import EvolutionEvaluation
from .genome import MechanismGenome

ScoredGenome = tuple[MechanismGenome, EvolutionEvaluation]


def select_parent(population: list[ScoredGenome],
                  rng: np.random.Generator,
                  tournament_size: int = 3) -> ScoredGenome:
    """Tournament selection by total fitness (lower is better)."""
    if not population:
        raise ValueError("cannot select from an empty population")
    if tournament_size < 1:
        raise ValueError("tournament_size must be positive")
    size = min(tournament_size, len(population))
    indices = rng.choice(len(population), size=size, replace=False)
    candidates = [population[int(index)] for index in indices]
    return min(candidates, key=lambda item: item[1].terms.total)


def select_survivors(population: list[ScoredGenome],
                     max_size: int) -> list[ScoredGenome]:
    """Keep the best unique structures, ordered by total fitness."""
    if max_size < 1:
        raise ValueError("max_size must be positive")
    survivors: dict[str, ScoredGenome] = {}
    for genome, evaluation in sorted(
            population, key=lambda item: item[1].terms.total):
        fingerprint = genome.fingerprint
        if fingerprint in survivors:
            continue
        survivors[fingerprint] = (genome, evaluation)
        if len(survivors) >= max_size:
            break
    return list(survivors.values())


def best_of(population: list[ScoredGenome]) -> ScoredGenome | None:
    if not population:
        return None
    return min(population, key=lambda item: item[1].terms.total)
