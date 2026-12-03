import numpy as np

from nia.exploration import GaussianHypothesis, HypothesisSet
from nia.metacognition import (
    NoveltyDetector,
    SplitConformal,
    assess,
    conflicting_explanations,
    expected_calibration_error,
    gaussian_calibration_report,
)
from nia.models import BayesianLinearRegression


def test_gaussian_calibration_report_coverage():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 5000)
    pred = np.zeros_like(y)
    std = np.ones_like(y)
    report = gaussian_calibration_report(y, pred, std)
    assert abs(report.empirical_coverage[-1] - 0.95) < 0.02
    assert report.ece < 0.03


def test_expected_calibration_error_is_zero_for_perfect_confidence():
    confidences = np.array([0.0, 0.0, 1.0, 1.0])
    correct = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(confidences, correct) == 0.0
    assert expected_calibration_error(np.array([0.9]), np.array([0.0])) > 0.0
    assert expected_calibration_error(np.array([0.0]), np.array([1.0])) == 1.0


def test_split_conformal_requires_calibration():
    conformal = SplitConformal()
    try:
        conformal.quantile(0.9)
    except ValueError:
        pass
    else:
        raise AssertionError("quantile() must reject uncalibrated state")


def test_split_conformal_coverage_guarantee():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 2000)
    pred = np.zeros_like(y)
    conformal = SplitConformal().calibrate(y[:1000], pred[:1000])
    coverage = conformal.empirical_coverage(y[1000:], pred[1000:], 0.9)
    assert 0.87 <= coverage <= 0.93


def test_novelty_detector_flags_out_of_distribution():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, size=(500, 2))
    detector = NoveltyDetector(0.01).fit(reference)
    assert not detector.is_novel(np.array([[0.1, -0.1]]))[0]
    assert detector.is_novel(np.array([[20.0, 20.0]]))[0]


def test_novelty_detector_supports_one_dimension():
    reference = np.arange(20.0).reshape(-1, 1)
    detector = NoveltyDetector(0.01).fit(reference)
    assert detector.score(np.array([[10.0]])).shape == (1,)
    assert detector.p_value(np.array([[10.0]])).shape == (1,)
    assert detector.is_novel(np.array([[1000.0]]))[0]


def test_assess_statuses():
    rng = np.random.default_rng(0)
    x = np.column_stack([np.ones(200), rng.normal(size=200)])
    y = x @ np.array([1.0, 2.0]) + rng.normal(0, 0.5, 200)
    model = BayesianLinearRegression(2, noise_var=0.25).fit(x, y)
    detector = NoveltyDetector(0.01).fit(x)
    assert assess(model, x[:1], detector).status == "known"
    assert assess(model, np.array([[1.0, 40.0]]), detector).status == "unknown"


def test_conflicting_explanations():
    a = GaussianHypothesis("a", lambda x: (np.zeros(x.shape[0]), np.ones(x.shape[0])))
    b = GaussianHypothesis("b", lambda x: (np.zeros(x.shape[0]), np.ones(x.shape[0])))
    hs = HypothesisSet([a, b])
    conflicts = conflicting_explanations(hs, np.array([[0.0]]), np.array([0.0]))
    assert len(conflicts) == 2
