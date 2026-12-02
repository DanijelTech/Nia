"""Active exploration: hypotheses, model comparison and experiment design."""
from .active import (
    expected_information_gain_discrete,
    linear_design_information_gain,
    mc_expected_information_gain,
    select_experiment,
    select_linear_design,
)
from .hypotheses import DiscreteHypothesis, GaussianHypothesis, HypothesisSet

__all__ = [
    "DiscreteHypothesis", "GaussianHypothesis", "HypothesisSet",
    "expected_information_gain_discrete", "linear_design_information_gain",
    "mc_expected_information_gain", "select_experiment", "select_linear_design",
]
