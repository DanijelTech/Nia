"""Conformal prediction under covariate shift and mechanism-level intervals.

Split conformal prediction assumes that calibration and test inputs are
exchangeable.  Real evidence is often collected under a shifted input
distribution, so the guarantee silently fails.  This module adds the
Tibshirani et al. weighted conformal construction: a density-ratio model
reweights calibration residuals, and the weighted quantile restores coverage
for the shifted test distribution.  It also provides a mechanism-level
wrapper so an executable :class:`~nia.core.mechanism.Mechanism` can report a
finite-sample interval instead of a bare point prediction.

The density-ratio model is a ridge-regularised logistic regression fitted with
Newton-Raphson.  No optional dependency and no opaque model is involved.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
from scipy.special import expit

from ..core.mechanism import Mechanism
from ..numerics import (
    decompose_predictive_variance,
    ensemble_predictive_variance,
    safe_solve,
)
from .calibration import SplitConformal


@dataclass(frozen=True)
class UncertaintyDecomposition:
    """Per-row aleatoric and epistemic predictive variances."""

    aleatoric: np.ndarray
    epistemic: np.ndarray

    def __post_init__(self) -> None:
        aleatoric = np.asarray(self.aleatoric, dtype=float)
        epistemic = np.asarray(self.epistemic, dtype=float)
        if aleatoric.shape != epistemic.shape:
            raise ValueError(
                "aleatoric and epistemic arrays must have the same shape")
        if np.any(aleatoric < 0.0) or np.any(epistemic < 0.0):
            raise ValueError("predictive variances must be non-negative")
        object.__setattr__(self, "aleatoric", aleatoric)
        object.__setattr__(self, "epistemic", epistemic)

    @property
    def total(self) -> np.ndarray:
        return np.asarray(self.aleatoric + self.epistemic, dtype=float)

    def summary(self) -> dict[str, float]:
        aleatoric = float(np.mean(self.aleatoric))
        epistemic = float(np.mean(self.epistemic))
        total = aleatoric + epistemic
        return {
            "mean_aleatoric_variance": aleatoric,
            "mean_epistemic_variance": epistemic,
            "mean_total_variance": total,
            "epistemic_fraction": epistemic / total if total > 0.0 else 0.0,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary(),
            "aleatoric": self.aleatoric.tolist(),
            "epistemic": self.epistemic.tolist(),
        }


def decompose_ensemble(predictions: np.ndarray,
                       variances: np.ndarray) -> UncertaintyDecomposition:
    """Split an ensemble forecast into aleatoric and epistemic variance."""
    aleatoric, epistemic = ensemble_predictive_variance(predictions, variances)
    return UncertaintyDecomposition(aleatoric, epistemic)


def decompose_parameter_uncertainty(
    noise_variance: float | np.ndarray,
    gradient: np.ndarray,
    parameter_covariance: np.ndarray,
) -> UncertaintyDecomposition:
    """Split a locally linearised predictive variance into its two sources."""
    aleatoric, epistemic = decompose_predictive_variance(
        noise_variance, gradient, parameter_covariance)
    return UncertaintyDecomposition(aleatoric, epistemic)


@dataclass
class DensityRatioWeights:
    """Estimate ``p_test(x) / p_calibration(x)`` with logistic regression."""

    ridge: float = 1e-6
    max_weight: float = 1e4
    min_weight: float = 1e-6
    max_iter: int = 100
    tolerance: float = 1e-8
    _mean: np.ndarray | None = field(default=None, init=False, repr=False)
    _scale: np.ndarray | None = field(default=None, init=False, repr=False)
    _coefficients: np.ndarray | None = field(default=None, init=False, repr=False)
    _n_calibration: int = field(default=0, init=False, repr=False)
    _n_test: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.ridge < 0.0:
            raise ValueError("ridge must be non-negative")
        if not 0.0 < self.min_weight <= self.max_weight:
            raise ValueError("weights must satisfy 0 < min_weight <= max_weight")
        if self.max_iter < 1:
            raise ValueError("max_iter must be positive")
        if self.tolerance <= 0.0:
            raise ValueError("tolerance must be positive")

    def _design(self, x: np.ndarray) -> np.ndarray:
        if self._mean is None or self._scale is None:
            raise ValueError("fit() must be called before weights()")
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if x.shape[1] != self._mean.size:
            raise ValueError(
                f"expected {self._mean.size} covariates, got {x.shape[1]}")
        standardised = (x - self._mean) / self._scale
        return np.column_stack([np.ones(x.shape[0]), standardised])

    def fit(self, calibration: np.ndarray,
            test: np.ndarray) -> "DensityRatioWeights":
        calibration = np.atleast_2d(np.asarray(calibration, dtype=float))
        test = np.atleast_2d(np.asarray(test, dtype=float))
        if calibration.shape[0] < 1 or test.shape[0] < 1:
            raise ValueError("calibration and test sets must be non-empty")
        if calibration.shape[1] != test.shape[1]:
            raise ValueError("calibration and test covariates must match")
        combined = np.vstack([calibration, test])
        mean = combined.mean(axis=0)
        scale = combined.std(axis=0)
        scale = np.where(scale <= 0.0, 1.0, scale)
        self._mean = mean
        self._scale = scale
        design = np.column_stack([
            np.ones(combined.shape[0]),
            (combined - mean) / scale,
        ])
        labels = np.concatenate([
            np.zeros(calibration.shape[0]),
            np.ones(test.shape[0]),
        ])
        coefficients = np.zeros(design.shape[1])
        penalty = self.ridge * np.eye(design.shape[1])
        # The intercept is not penalised; shrinking it would bias the prior
        # ratio between the calibration and test samples.
        penalty[0, 0] = 0.0
        for _ in range(self.max_iter):
            probability = expit(design @ coefficients)
            weights = np.clip(probability * (1.0 - probability), 1e-9, None)
            gradient = design.T @ (probability - labels) + penalty @ coefficients
            hessian = design.T @ (weights[:, None] * design) + penalty
            step = safe_solve(hessian, gradient)
            coefficients = coefficients - step
            if float(np.linalg.norm(step)) <= self.tolerance:
                break
        self._coefficients = coefficients
        self._n_calibration = calibration.shape[0]
        self._n_test = test.shape[0]
        return self

    def weights(self, x: np.ndarray) -> np.ndarray:
        """Return clipped density-ratio weights for each row of ``x``."""
        if self._coefficients is None:
            raise ValueError("fit() must be called before weights()")
        logit = self._design(x) @ self._coefficients
        # logit = log(p_test(x) / (1 - p_test(x))); the class-prior ratio
        # converts the posterior odds into the density ratio.
        ratio = np.exp(np.clip(logit, -50.0, 50.0)) * (
            self._n_calibration / self._n_test)
        return np.asarray(
            np.clip(ratio, self.min_weight, self.max_weight), dtype=float)

    def to_dict(self) -> dict[str, Any]:
        if self._coefficients is None:
            raise ValueError("fit() must be called before to_dict()")
        return {
            "ridge": self.ridge,
            "max_weight": self.max_weight,
            "min_weight": self.min_weight,
            "mean": self._mean.tolist() if self._mean is not None else [],
            "scale": self._scale.tolist() if self._scale is not None else [],
            "coefficients": self._coefficients.tolist(),
            "n_calibration": self._n_calibration,
            "n_test": self._n_test,
        }

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> "DensityRatioWeights":
        model = DensityRatioWeights(
            ridge=float(payload["ridge"]),
            max_weight=float(payload["max_weight"]),
            min_weight=float(payload["min_weight"]),
        )
        model._mean = np.asarray(payload["mean"], dtype=float)
        model._scale = np.asarray(payload["scale"], dtype=float)
        model._coefficients = np.asarray(payload["coefficients"], dtype=float)
        model._n_calibration = int(payload["n_calibration"])
        model._n_test = int(payload["n_test"])
        return model


@dataclass
class WeightedSplitConformal:
    """Split conformal with per-calibration-point importance weights.

    The weighted quantile is the smallest residual ``q`` such that
    ``sum_i w_i 1{R_i <= q} >= level * (sum_i w_i + w_test)``.  With uniform
    weights and ``w_test = 1`` it reduces to the standard split-conformal
    quantile used by :class:`~nia.metacognition.calibration.SplitConformal`.
    """

    residuals: np.ndarray = field(default_factory=lambda: np.array([]))
    weights: np.ndarray = field(default_factory=lambda: np.array([]))

    def calibrate(self, y_true: np.ndarray, y_pred: np.ndarray,
                  weights: np.ndarray | None = None) -> "WeightedSplitConformal":
        residuals = np.abs(
            np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
        if residuals.size == 0:
            raise ValueError("calibration set is empty")
        if weights is None:
            weights = np.ones(residuals.size)
        weights = np.asarray(weights, dtype=float)
        if weights.shape != residuals.shape:
            raise ValueError("weights must match the calibration residuals")
        if np.any(weights < 0.0):
            raise ValueError("weights must be non-negative")
        if float(np.sum(weights)) <= 0.0:
            raise ValueError("weights must have positive total mass")
        self.residuals = residuals
        self.weights = weights
        return self

    def _check(self) -> None:
        if self.residuals.size == 0 or self.weights.size == 0:
            raise ValueError("calibrate() must be called before quantile()")
        if self.residuals.shape != self.weights.shape:
            raise ValueError("residuals and weights are misaligned")

    def quantile(self, level: float, test_weight: float = 1.0) -> float:
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie in (0, 1)")
        if test_weight <= 0.0:
            raise ValueError("test_weight must be positive")
        self._check()
        order = np.argsort(self.residuals, kind="stable")
        residuals = self.residuals[order]
        weights = self.weights[order]
        total = float(np.sum(weights) + test_weight)
        threshold = level * total
        cumulative = np.cumsum(weights)
        index = int(np.searchsorted(cumulative, threshold, side="left"))
        if index >= residuals.size:
            return float(residuals[-1])
        return float(residuals[index])

    def interval(self, y_pred: np.ndarray, level: float = 0.9,
                 test_weight: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        q = self.quantile(level, test_weight)
        y_pred = np.asarray(y_pred, dtype=float)
        return y_pred - q, y_pred + q

    def empirical_coverage(self, y_true: np.ndarray, y_pred: np.ndarray,
                           level: float = 0.9,
                           test_weights: np.ndarray | None = None) -> float:
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred must have the same shape")
        if test_weights is None:
            lower, upper = self.interval(y_pred, level)
        else:
            test_weights = np.asarray(test_weights, dtype=float)
            if test_weights.shape != y_pred.shape:
                raise ValueError("test_weights must match y_pred")
            quantiles = np.array([
                self.quantile(level, float(weight)) for weight in test_weights
            ])
            lower = y_pred - quantiles
            upper = y_pred + quantiles
        return float(np.mean((y_true >= lower) & (y_true <= upper)))


class CovariateShiftConformal:
    """Weighted split conformal for a shifted test distribution."""

    def __init__(self, *, ridge: float = 1e-6,
                 max_weight: float = 1e4) -> None:
        self.density = DensityRatioWeights(ridge=ridge, max_weight=max_weight)
        self.conformal = WeightedSplitConformal()

    def calibrate(self, y_true: np.ndarray, y_pred: np.ndarray,
                  calibration_covariates: np.ndarray,
                  test_covariates: np.ndarray) -> "CovariateShiftConformal":
        self.density.fit(calibration_covariates, test_covariates)
        weights = self.density.weights(calibration_covariates)
        self.conformal.calibrate(y_true, y_pred, weights)
        return self

    def interval(self, y_pred: np.ndarray, test_covariates: np.ndarray,
                 level: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
        y_pred = np.asarray(y_pred, dtype=float)
        test_weights = self.density.weights(test_covariates)
        if test_weights.shape != y_pred.shape:
            raise ValueError(
                "test covariates must have one row per prediction")
        quantiles = np.array([
            self.conformal.quantile(level, float(weight))
            for weight in test_weights
        ])
        return y_pred - quantiles, y_pred + quantiles

    def empirical_coverage(self, y_true: np.ndarray, y_pred: np.ndarray,
                           test_covariates: np.ndarray,
                           level: float = 0.9) -> float:
        lower, upper = self.interval(y_pred, test_covariates, level)
        y_true = np.asarray(y_true, dtype=float)
        return float(np.mean((y_true >= lower) & (y_true <= upper)))


class MechanismConformal:
    """Finite-sample prediction intervals around a mechanism's point output."""

    def __init__(self) -> None:
        self.conformal = SplitConformal()
        self.mechanism: Mechanism | None = None
        self.output: str | None = None
        self.inputs: list[str] = []
        self.calibration_rows = 0

    def calibrate(self, mechanism: Mechanism,
                  data: Mapping[str, np.ndarray]) -> "MechanismConformal":
        outputs = sorted(mechanism.algebraic_outputs())
        if len(outputs) != 1:
            raise ValueError(
                "mechanism conformal calibration needs exactly one "
                f"algebraic output, got {outputs}")
        output = outputs[0]
        inputs = mechanism.external_inputs()
        missing = [name for name in [*inputs, output] if name not in data]
        if missing:
            raise KeyError(f"calibration data lacks columns {missing}")
        lengths = {len(np.asarray(data[name])) for name in [*inputs, output]}
        if len(lengths) != 1:
            raise ValueError("calibration columns must have equal length")
        n = lengths.pop()
        if n < 2:
            raise ValueError("mechanism conformal needs at least two rows")
        observed: list[float] = []
        predicted: list[float] = []
        for index in range(n):
            point = {name: float(np.asarray(data[name])[index])
                     for name in inputs}
            try:
                value = mechanism.predict(point).values
            except (ValueError, KeyError, ZeroDivisionError):
                continue
            if output not in value:
                continue
            observed.append(float(np.asarray(data[output])[index]))
            predicted.append(float(value[output]))
        if len(observed) < 2:
            raise ValueError(
                "fewer than two calibration rows produced a valid prediction")
        self.conformal.calibrate(np.asarray(observed), np.asarray(predicted))
        self.mechanism = mechanism
        self.output = output
        self.inputs = inputs
        self.calibration_rows = len(observed)
        return self

    def _point_prediction(self, point: Mapping[str, float]) -> float:
        if self.mechanism is None or self.output is None:
            raise ValueError("calibrate() must be called before predicting")
        value = self.mechanism.predict(dict(point)).values
        if self.output not in value:
            raise KeyError(f"mechanism did not produce {self.output!r}")
        return float(value[self.output])

    def interval(self, point: Mapping[str, float], level: float = 0.9
                 ) -> tuple[float, float]:
        prediction = self._point_prediction(point)
        q = self.conformal.quantile(level)
        return prediction - q, prediction + q

    def empirical_coverage(self, data: Mapping[str, np.ndarray],
                           level: float = 0.9) -> float:
        if self.mechanism is None or self.output is None:
            raise ValueError("calibrate() must be called before coverage")
        missing = [name for name in [*self.inputs, self.output]
                   if name not in data]
        if missing:
            raise KeyError(f"coverage data lacks columns {missing}")
        n = len(np.asarray(data[self.output]))
        hits = 0
        total = 0
        for index in range(n):
            point = {name: float(np.asarray(data[name])[index])
                     for name in self.inputs}
            try:
                lower, upper = self.interval(point, level)
            except (ValueError, KeyError, ZeroDivisionError):
                continue
            observed = float(np.asarray(data[self.output])[index])
            total += 1
            hits += int(lower <= observed <= upper)
        if total == 0:
            raise ValueError("no coverage row produced a valid interval")
        return hits / total

    def to_dict(self) -> dict[str, Any]:
        if self.mechanism is None or self.output is None:
            raise ValueError("calibrate() must be called before to_dict()")
        return {
            "mechanism": self.mechanism.id,
            "output": self.output,
            "inputs": list(self.inputs),
            "calibration_rows": self.calibration_rows,
            "quantile_90": self.conformal.quantile(0.9),
        }
