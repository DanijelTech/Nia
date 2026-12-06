"""Core knowledge representation: evidence, mechanisms and their network."""
from .compression import (
    CompressionResult, compress_mechanism, design_points, prediction_error,
)
from .coarse_grain import (
    CoarseGraining, CoarseGrainingResult, aggregate_columns,
    coarse_grain_mechanisms,
)
from .explanation import (
    Contribution, Explanation, causal_pathways, explain_contrastive,
    explain_counterfactual, explain_pathway,
)
from .evidence import Evidence
from .invariants import (
    Invariant, Symmetry, discover_linear_invariants,
    discover_polynomial_invariants, discover_symmetries, invariant_residuals,
)
from .mechanism import (
    DeeperExplanation, Entity, FalsifyingCondition, FalsifyingOutcome,
    FalsifyingPlan, Law, Mechanism, MechanismDiff, Prediction,
    PredictionResult, Property, QualitativeRelation, Relation,
    ValidityCondition,
)
from .network import (
    LevelConsistencyReport, LevelInconsistency, MechanismHierarchy,
    MechanismNetwork, SharedStructure, UnderstandingCompressionResult,
    condition_implies, qualitative_behaviors, redundant_condition_indices,
    unused_entity_names,
)
from .unification import (
    RoleBinding, SharedPrinciple, SpecializationResult, TransferResult,
    build_shared_principle,
)

__all__ = [
    "Evidence", "Entity", "Law", "Mechanism", "MechanismDiff",
    "Prediction", "PredictionResult",
    "Property", "Relation", "ValidityCondition", "MechanismNetwork", "SharedStructure",
    "CompressionResult", "compress_mechanism", "design_points", "prediction_error",
    "DeeperExplanation", "FalsifyingCondition", "FalsifyingOutcome", "FalsifyingPlan",
    "QualitativeRelation", "Invariant", "Symmetry",
    "CoarseGraining", "CoarseGrainingResult", "aggregate_columns",
    "coarse_grain_mechanisms", "Contribution", "Explanation",
    "causal_pathways", "explain_contrastive", "explain_counterfactual",
    "explain_pathway",
    "discover_linear_invariants", "discover_polynomial_invariants",
    "discover_symmetries", "invariant_residuals",
    "MechanismHierarchy", "LevelInconsistency", "LevelConsistencyReport",
    "UnderstandingCompressionResult", "condition_implies",
    "qualitative_behaviors", "redundant_condition_indices", "unused_entity_names",
    "RoleBinding", "SharedPrinciple", "SpecializationResult",
    "TransferResult", "build_shared_principle",
]
