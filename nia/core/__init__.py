"""Core knowledge representation: evidence, mechanisms and their network."""
from .compression import (
    CompressionResult, compress_mechanism, design_points, prediction_error,
)
from .evidence import Evidence
from .mechanism import (
    DeeperExplanation, Entity, FalsifyingCondition, FalsifyingOutcome,
    FalsifyingPlan, Law, Mechanism, Prediction, PredictionResult, Property,
    QualitativeRelation, Relation, ValidityCondition,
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
    "Evidence", "Entity", "Law", "Mechanism", "Prediction", "PredictionResult",
    "Property", "Relation", "ValidityCondition", "MechanismNetwork", "SharedStructure",
    "CompressionResult", "compress_mechanism", "design_points", "prediction_error",
    "DeeperExplanation", "FalsifyingCondition", "FalsifyingOutcome", "FalsifyingPlan",
    "QualitativeRelation",
    "MechanismHierarchy", "LevelInconsistency", "LevelConsistencyReport",
    "UnderstandingCompressionResult", "condition_implies",
    "qualitative_behaviors", "redundant_condition_indices", "unused_entity_names",
    "RoleBinding", "SharedPrinciple", "SpecializationResult",
    "TransferResult", "build_shared_principle",
]
