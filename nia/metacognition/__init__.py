"""Metacognition: calibration, novelty and uncertainty assessment."""
from .calibration import (
    CalibrationReport,
    SplitConformal,
    expected_calibration_error,
    gaussian_calibration_report,
)
from .conflict import conflicting_explanations
from .growth import UnderstandingSnapshot, understanding_snapshot
from .novelty import MetacognitiveAssessment, NoveltyDetector, assess
from .self_model import SelfModel
from .understanding_assessment import (
    UnderstandingAssessment,
    assess as assess_understanding,
)
from .unknown_detector import UnknownDetector, UnknownRegion

__all__ = [
    "CalibrationReport", "SplitConformal", "expected_calibration_error",
    "gaussian_calibration_report", "conflicting_explanations",
    "MetacognitiveAssessment", "NoveltyDetector", "assess",
    "UnderstandingSnapshot", "understanding_snapshot",
    "SelfModel", "UnderstandingAssessment", "assess_understanding",
    "UnknownDetector", "UnknownRegion",
]
