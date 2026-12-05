"""Metacognition: calibration, novelty and uncertainty assessment."""
from .calibration import (
    CalibrationReport,
    SplitConformal,
    expected_calibration_error,
    gaussian_calibration_report,
)
from .conflict import conflicting_explanations
from .coverage import CoverageReport, novelty_coverage
from .growth import UnderstandingSnapshot, understanding_snapshot
from .novelty import MetacognitiveAssessment, NoveltyDetector, assess
from .self_model import SelfModel
from .understanding_assessment import (
    COMPRESSION_MARKER,
    SUPPORT_SOURCES,
    SupportSignals,
    UnderstandingAssessment,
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
    "CoverageReport", "novelty_coverage",
    "gaussian_calibration_report", "conflicting_explanations",
    "MetacognitiveAssessment", "NoveltyDetector", "assess",
    "UnderstandingSnapshot", "understanding_snapshot",
    "SelfModel", "UnderstandingAssessment", "assess_understanding",
    "SupportSignals", "support_signals", "support_signals_from_sources",
    "evidence_sources", "explanatory_depth", "explanatory_depth_from_sources",
    "SUPPORT_SOURCES", "COMPRESSION_MARKER",
    "UnknownDetector", "UnknownRegion",
]
