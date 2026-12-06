import numpy as np
import pytest

from nia.core.mechanism import Entity, Law, Mechanism, ValidityCondition
from nia.discovery.parametric import fit_parametric_model, templates
from nia.expression import Binary, Param, Var
from nia.metacognition import (
    CovariateShiftConformal,
    DensityRatioWeights,
    MechanismConformal,
    SplitConformal,
    WeightedSplitConformal,
    decompose_ensemble,
    decompose_parameter_uncertainty,
)
from nia.uncertainty import Gaussian


def _linear_mechanism() -> Mechanism:
    law = Law(
        "linear_law", ["x"], ["y"],
        {"y": Binary("mul", Param("a"), Var("x"))},
        {"a": Gaussian([2.0], [[1e-8]])})
    return Mechanism(
        id="linear", name="linear", domain="toy",
        entities=[Entity("x"), Entity("y")],
        laws=[law], causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 10.0)])


def test_ensemble_decomposition_separates_noise_from_disagreement():
    predictions = np.array([[1.0, 2.0], [1.2, 1.8], [0.8, 2.2]])
    variances = np.full_like(predictions, 0.5)
    decomposition = decompose_ensemble(predictions, variances)
    assert np.allclose(decomposition.aleatoric, 0.5)
    assert np.allclose(
        decomposition.epistemic, np.var(predictions, axis=0, ddof=1))
    assert np.allclose(
        decomposition.total, decomposition.aleatoric + decomposition.epistemic)
    single = decompose_ensemble(predictions[:1], variances[:1])
    assert np.allclose(single.epistemic, 0.0)


def test_parameter_uncertainty_decomposition_matches_gaussian_propagation():
    gradient = np.array([[1.0, 2.0], [2.0, -1.0]])
    covariance = np.diag([0.1, 0.2])
    decomposition = decompose_parameter_uncertainty(0.25, gradient, covariance)
    assert np.allclose(decomposition.aleatoric, 0.25)
    assert np.allclose(decomposition.epistemic, [0.9, 0.6])
    assert decomposition.summary()["epistemic_fraction"] > 0.0


def test_weighted_conformal_quantile_respects_weight_mass():
    conformal = WeightedSplitConformal().calibrate(
        np.array([0.0, 0.0, 0.0, 0.0]),
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([1.0, 1.0, 1.0, 1.0]))
    assert conformal.quantile(0.5) == pytest.approx(3.0)
    concentrated = WeightedSplitConformal().calibrate(
        np.array([0.0, 0.0, 0.0, 0.0]),
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([0.0, 0.0, 0.0, 1.0]))
    assert concentrated.quantile(0.5) == pytest.approx(4.0)


def test_density_ratio_weights_favour_the_test_region():
    rng = np.random.default_rng(0)
    calibration = rng.normal(0.0, 1.0, size=(800, 1))
    test = rng.normal(2.0, 1.0, size=(800, 1))
    model = DensityRatioWeights().fit(calibration, test)
    calibration_weight = float(np.median(model.weights(np.array([[0.0]]))))
    test_weight = float(np.median(model.weights(np.array([[2.0]]))))
    assert test_weight > 2.0 * calibration_weight
    restored = DensityRatioWeights.from_dict(model.to_dict())
    assert np.allclose(restored.weights(calibration),
                       model.weights(calibration))


def test_covariate_shift_conformal_restores_coverage_under_heteroscedasticity():
    rng = np.random.default_rng(1)
    calibration_x = rng.normal(0.0, 1.0, size=2000)
    test_x = rng.normal(2.0, 1.0, size=2000)
    calibration_y = 2.0 * calibration_x + rng.normal(
        0.0, 1.0 + np.abs(calibration_x))
    test_y = 2.0 * test_x + rng.normal(0.0, 1.0 + np.abs(test_x))
    calibration_prediction = 2.0 * calibration_x
    test_prediction = 2.0 * test_x

    naive = SplitConformal().calibrate(calibration_y, calibration_prediction)
    naive_coverage = naive.empirical_coverage(
        test_y, test_prediction, 0.9)
    shifted = CovariateShiftConformal().calibrate(
        calibration_y, calibration_prediction,
        calibration_x.reshape(-1, 1), test_x.reshape(-1, 1))
    shifted_coverage = shifted.empirical_coverage(
        test_y, test_prediction, test_x.reshape(-1, 1), 0.9)
    assert naive_coverage < 0.88
    assert abs(shifted_coverage - 0.9) < 0.05
    assert shifted_coverage > naive_coverage + 0.02


def test_mechanism_conformal_interval_covers_holdout():
    rng = np.random.default_rng(2)
    calibration_x = rng.uniform(0.0, 10.0, size=500)
    holdout_x = rng.uniform(0.0, 10.0, size=500)
    calibration = {"x": calibration_x,
                   "y": 2.0 * calibration_x + rng.normal(0.0, 0.5, 500)}
    holdout = {"x": holdout_x,
               "y": 2.0 * holdout_x + rng.normal(0.0, 0.5, 500)}
    conformal = MechanismConformal().calibrate(
        _linear_mechanism(), calibration)
    lower, upper = conformal.interval({"x": 5.0}, 0.9)
    assert lower < 10.0 < upper
    coverage = conformal.empirical_coverage(holdout, 0.9)
    assert 0.86 <= coverage <= 0.94
    assert conformal.to_dict()["calibration_rows"] == 500


def test_parametric_model_exposes_predictive_components():
    rng = np.random.default_rng(3)
    x = rng.uniform(0.5, 5.0, size=400)
    y = 3.0 * x + rng.normal(0.0, 0.2, 400)
    template = next(
        candidate for candidate in templates(["x"], max_params=3)
        if candidate.expr.parameters() == {"p0", "p1"}
        and "pow" in str(candidate.expr))
    model = fit_parametric_model(template, {"x": x}, y)
    variables = {"x": np.array([1.0, 2.0, 3.0])}
    aleatoric, epistemic = model.predictive_components(variables)
    total = aleatoric + epistemic
    assert np.all(aleatoric > 0.0)
    assert np.all(epistemic >= 0.0)
    assert np.allclose(model.predictive_std(variables) ** 2, total)
