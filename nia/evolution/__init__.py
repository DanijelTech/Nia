"""Mechanism evolution: genome, variation, selection, archive and lineage."""
from .archive import ArchiveEntry, EvolutionArchive
from .engine import EvolutionConfig, EvolutionEngine, EvolutionReport
from .evaluation import (
    EvolutionEvaluation, EvolutionTerms, evaluate_mechanism,
    structural_explanatory_depth,
)
from .genome import (
    MechanismGenome, behaviour_descriptor, feature_set,
    structural_fingerprint,
)
from .lineage import LineageRecord, LineageStore
from .selection import best_of, select_parent, select_survivors
from .variation import MechanismVariator, VariationConfig

__all__ = [
    "ArchiveEntry", "EvolutionArchive",
    "EvolutionConfig", "EvolutionEngine", "EvolutionReport",
    "EvolutionEvaluation", "EvolutionTerms", "evaluate_mechanism",
    "structural_explanatory_depth",
    "MechanismGenome", "behaviour_descriptor", "feature_set",
    "structural_fingerprint",
    "LineageRecord", "LineageStore",
    "best_of", "select_parent", "select_survivors",
    "MechanismVariator", "VariationConfig",
]
