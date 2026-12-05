"""Structural experiment design and active validity search."""
from .discriminate import (
    DiscriminationResult, ExperimentRecord, discriminate, observe_point,
)
from .structural import (
    DesignPoint, DiscriminationPlan, design_discrimination,
    posterior_over_hypotheses, predictive_moments, predictive_samples,
    shared_input_bounds, standardized_disagreement,
    structural_information_gain,
)
from .validity import ValidityBoundary, ValidityProbe, search_validity_boundary

__all__ = [
    "DiscriminationResult", "ExperimentRecord", "discriminate", "observe_point",
    "DesignPoint", "DiscriminationPlan", "design_discrimination",
    "posterior_over_hypotheses", "predictive_moments", "predictive_samples",
    "shared_input_bounds", "standardized_disagreement",
    "structural_information_gain",
    "ValidityBoundary", "ValidityProbe", "search_validity_boundary",
]
