"""Core knowledge representation: evidence, mechanisms and their network."""
from .compression import CompressionResult, compress_mechanism
from .evidence import Evidence
from .mechanism import (
    Entity, Law, Mechanism, Prediction, PredictionResult, Property, Relation,
    ValidityCondition,
)
from .network import MechanismNetwork, SharedStructure
from .unification import (
    RoleBinding, SharedPrinciple, TransferResult, build_shared_principle,
)

__all__ = [
    "Evidence", "Entity", "Law", "Mechanism", "Prediction", "PredictionResult",
    "Property", "Relation", "ValidityCondition", "MechanismNetwork", "SharedStructure",
    "CompressionResult", "compress_mechanism",
    "RoleBinding", "SharedPrinciple", "TransferResult", "build_shared_principle",
]
