"""Metacognition: calibration, novelty and uncertainty assessment."""
from .calibration import (
    CalibrationReport,
    SplitConformal,
    expected_calibration_error,
    gaussian_calibration_report,
)
from .conformal import (
    CovariateShiftConformal,
    DensityRatioWeights,
    MechanismConformal,
    UncertaintyDecomposition,
    WeightedSplitConformal,
    decompose_ensemble,
    decompose_parameter_uncertainty,
)
from .conflict import conflicting_explanations
from .competence import (
    CompetenceModel, CompetenceOutcome, CompetencePrediction, Regime,
)
from .coverage import CoverageReport, novelty_coverage
from .gaps import GapAction, route_gap, route_gaps
from .growth import UnderstandingSnapshot, understanding_snapshot
from .novelty import MetacognitiveAssessment, NoveltyDetector, assess
from .representation import (
    RepresentationAttempt, RepresentationChange, RepresentationDiagnosis,
    build_derived_data, diagnose_representation, representation_profile,
    rewrite_to_original,
)
from .self_model import SelfModel
from .understanding_assessment import (
    COMPRESSION_MARKER,
    SUPPORT_SOURCES,
    MechanismUnderstanding,
    SupportSignals,
    UNDERSTANDING_STEPS,
    UnderstandingAssessment,
    UnderstandingGate,
    UnderstandingStep,
    assess as assess_understanding,
    evidence_sources,
    explanatory_depth,
    explanatory_depth_from_sources,
    support_signals,
    support_signals_from_sources,
)
from .unknown_detector import UnknownDetector, UnknownRegion

__all__ = [
    "CalibrationReport", "SplitConformal", "expected_calibration_error",
    "CovariateShiftConformal", "DensityRatioWeights", "MechanismConformal",
    "UncertaintyDecomposition", "WeightedSplitConformal",
    "decompose_ensemble", "decompose_parameter_uncertainty",
    "CompetenceModel", "CompetenceOutcome", "CompetencePrediction", "Regime",
    "GapAction", "route_gap", "route_gaps",
    "RepresentationAttempt", "RepresentationChange", "RepresentationDiagnosis",
    "build_derived_data", "diagnose_representation", "representation_profile",
    "rewrite_to_original",
    "CoverageReport", "novelty_coverage",
    "gaussian_calibration_report", "conflicting_explanations",
    "MetacognitiveAssessment", "NoveltyDetector", "assess",
    "UnderstandingSnapshot", "understanding_snapshot",
    "SelfModel", "UnderstandingAssessment", "assess_understanding",
    "UnderstandingGate", "UnderstandingStep", "MechanismUnderstanding",
    "UNDERSTANDING_STEPS",
    "SupportSignals", "support_signals", "support_signals_from_sources",
    "evidence_sources", "explanatory_depth", "explanatory_depth_from_sources",
    "SUPPORT_SOURCES", "COMPRESSION_MARKER",
    "UnknownDetector", "UnknownRegion",
]
