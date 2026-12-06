"""Numerical primitives shared by every NIA subsystem.

The functions here are deliberately dependency-light (numpy/scipy only) so
that the reasoning layers above them can be audited without hidden magic.
"""
from .linalg import (
    safe_solve,
    safe_inv,
    logdet,
    gaussian_entropy,
    partial_covariance,
    mahalanobis,
    nearest_psd,
)
from .stats import (
    covariance,
    decompose_predictive_variance,
    ensemble_predictive_variance,
    partial_correlation,
    fisher_z_test,
)

__all__ = [
    "safe_solve",
    "safe_inv",
    "logdet",
    "gaussian_entropy",
    "partial_covariance",
    "mahalanobis",
    "nearest_psd",
    "covariance",
    "decompose_predictive_variance",
    "ensemble_predictive_variance",
    "partial_correlation",
    "fisher_z_test",
]
